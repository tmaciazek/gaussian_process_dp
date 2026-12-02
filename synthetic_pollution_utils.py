import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class LatentPollutionFields:
    """
    Vectorized collection of smooth latent pollution fields on [0,1]^2.

    If X has shape (..., 2), then:

        fields(X) has shape (n_fields, ...)
        fields(X, field_idx=i) has shape (...)

    The raw field is a mixture of smooth anisotropic Gaussian plumes plus an
    optional weak linear background trend. Optionally, a sigmoid nonlinearity
    can be applied to the raw plume score before min-max normalization.

    Fields are min-max normalized if normalization_shift and
    normalization_scale are stored, so approximately:

        0 <= f_*(x) <= 1,
        max_x f_*(x) = 1.
    """

    b0: np.ndarray                    # shape (n_fields,)
    beta: np.ndarray                  # shape (n_fields, 2)
    centers: np.ndarray               # shape (n_fields, Kmax, 2)
    amplitudes: np.ndarray            # shape (n_fields, Kmax)
    inv_covs: np.ndarray              # shape (n_fields, Kmax, 2, 2)
    active_mask: np.ndarray           # shape (n_fields, Kmax)
    Ks: np.ndarray                    # shape (n_fields,)
    widths: np.ndarray                # shape (n_fields, Kmax, 2)
    angles: np.ndarray                # shape (n_fields, Kmax)

    nonlinearity: str = "identity"    # "identity" or "sigmoid"
    sigmoid_gamma: Optional[np.ndarray] = None          # shape (n_fields,)
    sigmoid_shift: Optional[np.ndarray] = None          # shape (n_fields,)
    sigmoid_center_quantile: Optional[float] = None

    normalization_shift: Optional[np.ndarray] = None    # raw/transformed min, shape (n_fields,)
    normalization_scale: Optional[np.ndarray] = None    # max - min, shape (n_fields,)

    @property
    def n_fields(self):
        return self.b0.shape[0]

    @property
    def Kmax(self):
        return self.centers.shape[1]

    def __call__(self, X, field_idx=None, normalize=True, apply_nonlinearity=True):
        """
        Evaluate the latent field(s) at locations X.

        Parameters
        ----------
        X : ndarray
            Locations with shape (..., 2).
        field_idx : int, slice, list, ndarray, or None
            If None, evaluate all fields.
            If int, evaluate only one field.
        normalize : bool
            If True, apply stored min-max normalization.
        apply_nonlinearity : bool
            If True, apply the stored nonlinearity before normalization.
            This is mainly useful internally: for sigmoid fields, setting this
            to False evaluates the underlying smooth plume score h(x).

        Returns
        -------
        values : ndarray
            If field_idx is None: shape (n_fields, ...)
            If field_idx is int: shape (...)
        """
        X = np.asarray(X)

        if X.shape[-1] != 2:
            raise ValueError("X must have shape (..., 2).")

        scalar_field = np.isscalar(field_idx)

        if field_idx is None:
            idx = slice(None)
        else:
            idx = field_idx

        b0 = self.b0[idx]
        beta = self.beta[idx]
        centers = self.centers[idx]
        amplitudes = self.amplitudes[idx]
        inv_covs = self.inv_covs[idx]
        active_mask = self.active_mask[idx]

        shift = None
        scale = None
        if self.normalization_scale is not None:
            shift = self.normalization_shift[idx]
            scale = self.normalization_scale[idx]

        sigmoid_gamma = None
        sigmoid_shift = None
        if self.nonlinearity == "sigmoid" and apply_nonlinearity:
            if self.sigmoid_gamma is None or self.sigmoid_shift is None:
                raise RuntimeError(
                    "Sigmoid fields require sigmoid_gamma and sigmoid_shift."
                )
            sigmoid_gamma = self.sigmoid_gamma[idx]
            sigmoid_shift = self.sigmoid_shift[idx]

        if scalar_field:
            b0 = b0[None]
            beta = beta[None, :]
            centers = centers[None, :, :]
            amplitudes = amplitudes[None, :]
            inv_covs = inv_covs[None, :, :, :]
            active_mask = active_mask[None, :]

            if scale is not None:
                shift = shift[None]
                scale = scale[None]

            if sigmoid_gamma is not None:
                sigmoid_gamma = sigmoid_gamma[None]
                sigmoid_shift = sigmoid_shift[None]

        X_shape = X.shape[:-1]
        X_flat = X.reshape(-1, 2)

        values = _evaluate_base_field(
            X_flat=X_flat,
            b0=b0,
            beta=beta,
            centers=centers,
            amplitudes=amplitudes,
            inv_covs=inv_covs,
            active_mask=active_mask,
        )

        if self.nonlinearity == "sigmoid" and apply_nonlinearity:
            values = _stable_sigmoid(
                sigmoid_gamma[:, None] * (values - sigmoid_shift[:, None])
            )
        elif self.nonlinearity != "identity" and apply_nonlinearity:
            raise ValueError(f"Unknown nonlinearity: {self.nonlinearity!r}")

        if normalize and scale is not None:
            values = (values - shift[:, None]) / scale[:, None]

        values = values.reshape((values.shape[0],) + X_shape)

        if scalar_field:
            return values[0]

        return values

    def field_metadata(self, i):
        """
        Return metadata for field i, with inactive padded plumes removed.
        """
        K = int(self.Ks[i])

        return {
            "field_idx": i,
            "K": K,
            "b0": self.b0[i],
            "beta": self.beta[i],
            "centers": self.centers[i, :K],
            "amplitudes": self.amplitudes[i, :K],
            "widths": self.widths[i, :K],
            "angles": self.angles[i, :K],
            "nonlinearity": self.nonlinearity,
            "sigmoid_gamma": (
                None if self.sigmoid_gamma is None else self.sigmoid_gamma[i]
            ),
            "sigmoid_shift": (
                None if self.sigmoid_shift is None else self.sigmoid_shift[i]
            ),
            "sigmoid_center_quantile": self.sigmoid_center_quantile,
            "normalization_shift": (
                None if self.normalization_shift is None
                else self.normalization_shift[i]
            ),
            "normalization_scale": (
                None if self.normalization_scale is None
                else self.normalization_scale[i]
            ),
        }


def _evaluate_base_field(
    X_flat,
    b0,
    beta,
    centers,
    amplitudes,
    inv_covs,
    active_mask,
):
    """
    Evaluate the underlying smooth plume score h(x), without nonlinearities or
    min-max normalization.
    """
    # Background contribution: shape (n_selected_fields, n_points)
    values = b0[:, None] + beta @ X_flat.T

    # Plume contribution.
    # diff shape: (n_selected_fields, Kmax, n_points, 2)
    diff = X_flat[None, None, :, :] - centers[:, :, None, :]

    # quad[n,k,p] = diff[n,k,p]^T inv_covs[n,k] diff[n,k,p]
    quad = np.einsum(
        "nkpd,nkde,nkpe->nkp",
        diff,
        inv_covs,
        diff,
        optimize=True,
    )

    active_amplitudes = amplitudes * active_mask
    plume_values = active_amplitudes[:, :, None] * np.exp(-0.5 * quad)

    return values + plume_values.sum(axis=1)


def _stable_sigmoid(z):
    """
    Numerically stable sigmoid for array inputs.
    """
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _make_inv_covs(widths, angles):
    """
    Vectorized inverse covariance matrices for anisotropic Gaussian plumes.

    Parameters
    ----------
    widths : ndarray
        Shape (n_fields, Kmax, 2), storing (ell1, ell2).
    angles : ndarray
        Shape (n_fields, Kmax).

    Returns
    -------
    inv_covs : ndarray
        Shape (n_fields, Kmax, 2, 2).
    """
    ell1 = widths[:, :, 0]
    ell2 = widths[:, :, 1]

    a = 1.0 / ell1**2
    b = 1.0 / ell2**2

    c = np.cos(angles)
    s = np.sin(angles)

    inv_covs = np.zeros(widths.shape[:2] + (2, 2))

    inv_covs[:, :, 0, 0] = c**2 * a + s**2 * b
    inv_covs[:, :, 1, 1] = s**2 * a + c**2 * b
    inv_covs[:, :, 0, 1] = c * s * (a - b)
    inv_covs[:, :, 1, 0] = inv_covs[:, :, 0, 1]

    return inv_covs


def make_unit_square_grid(m=180):
    """
    Create an m x m grid over [0,1]^2.

    Returns
    -------
    x : ndarray
    y : ndarray
    X1 : ndarray
    X2 : ndarray
    X : ndarray
        Shape (m, m, 2).
    """
    x = np.linspace(0.0, 1.0, m)
    y = np.linspace(0.0, 1.0, m)

    X1, X2 = np.meshgrid(x, y, indexing="xy")
    X = np.stack([X1, X2], axis=-1)

    return x, y, X1, X2, X


def sample_latent_pollution_fields(
    n_fields,
    seed=0,
    K=None,
    Kmax=4,
    min_width=0.08,
    max_width=0.20,
    anisotropy_max=2.0,
    background_strength=0.0,
    nonlinearity="identity",
    sigmoid_gamma=5.0,
    sigmoid_center_quantile=0.65,
    normalize_range=True,
    reference_grid_size=180,
):
    """
    Sample several smooth random latent pollution fields on [0,1]^2.

    Each field starts from a mixture of smooth anisotropic Gaussian plumes plus
    an optional weak linear background trend. Optionally, the smooth plume score
    h(x) is transformed through a sigmoid:

        f_raw(x) = sigmoid(gamma * (h(x) - q)),

    where q is a per-field reference-grid quantile of h. This produces broader,
    plateau-like high-pollution regions while retaining smooth boundaries.

    If normalize_range=True, each final field is min-max normalized over a dense
    reference grid, so approximately:

        min_x f_*(x) = 0,
        max_x f_*(x) = 1.

    Parameters
    ----------
    n_fields : int
        Number of latent fields to sample.
    seed : int
        Random seed.
    K : int, array-like, or None
        Number of plumes per field. If None, sampled uniformly from
        {1, ..., Kmax}. If int, all fields use that K.
    Kmax : int
        Maximum number of plumes.
    min_width, max_width : float
        Plume width range. Smaller values give less overlap.
    anisotropy_max : float
        Maximum anisotropy ratio.
    background_strength : float
        Standard deviation of the linear background gradient.
    nonlinearity : {"identity", "sigmoid"}
        If "identity", use the raw plume mixture. If "sigmoid", apply a
        sigmoid to the centred plume score before normalization.
    sigmoid_gamma : float
        Slope of the sigmoid nonlinearity. Larger values give sharper region
        boundaries.
    sigmoid_center_quantile : float
        Reference-grid quantile used to centre h(x) before applying the sigmoid.
        For example, 0.65 centres the transition around the upper 35% of the
        smooth plume score.
    normalize_range : bool
        If True, min-max normalize each final field to [0, 1].
    reference_grid_size : int
        Grid size used to estimate sigmoid centres and min/max values.

    Returns
    -------
    fields : LatentPollutionFields
        Vectorized latent field object.
    """
    rng = np.random.default_rng(seed)

    n_fields = int(n_fields)
    if n_fields <= 0:
        raise ValueError("n_fields must be positive.")

    if nonlinearity not in {"identity", "sigmoid"}:
        raise ValueError("nonlinearity must be either 'identity' or 'sigmoid'.")

    if sigmoid_gamma <= 0:
        raise ValueError("sigmoid_gamma must be positive.")

    if not (0.0 < sigmoid_center_quantile < 1.0):
        raise ValueError("sigmoid_center_quantile must lie in (0, 1).")

    if K is None:
        Ks = rng.integers(1, Kmax + 1, size=n_fields)
    elif np.isscalar(K):
        K = int(K)
        if not (1 <= K <= Kmax):
            raise ValueError("K must satisfy 1 <= K <= Kmax.")
        Ks = np.full(n_fields, K)
    else:
        Ks = np.asarray(K, dtype=int)
        if Ks.shape != (n_fields,):
            raise ValueError("If K is array-like, it must have shape (n_fields,).")
        if np.any((Ks < 1) | (Ks > Kmax)):
            raise ValueError("All entries of K must satisfy 1 <= K <= Kmax.")

    active_mask = np.arange(Kmax)[None, :] < Ks[:, None]

    # Weak background variation.
    b0 = rng.normal(0.0, 0.15, size=n_fields)
    beta = rng.normal(0.0, background_strength, size=(n_fields, 2))

    # Plume parameters.
    centers = rng.uniform(0.12, 0.88, size=(n_fields, Kmax, 2))

    amplitudes = rng.uniform(0.7, 1.4, size=(n_fields, Kmax))
    amplitudes = amplitudes * active_mask

    ell1 = rng.uniform(min_width, max_width, size=(n_fields, Kmax))
    anisotropy = rng.uniform(1.0, anisotropy_max, size=(n_fields, Kmax))
    ell2 = ell1 / anisotropy

    widths = np.stack([ell1, ell2], axis=-1)
    angles = rng.uniform(0.0, np.pi, size=(n_fields, Kmax))

    inv_covs = _make_inv_covs(widths, angles)

    fields = LatentPollutionFields(
        b0=b0,
        beta=beta,
        centers=centers,
        amplitudes=amplitudes,
        inv_covs=inv_covs,
        active_mask=active_mask.astype(float),
        Ks=Ks,
        widths=widths,
        angles=angles,
        nonlinearity=nonlinearity,
        sigmoid_gamma=(
            np.full(n_fields, float(sigmoid_gamma))
            if nonlinearity == "sigmoid" else None
        ),
        sigmoid_shift=None,
        sigmoid_center_quantile=(
            float(sigmoid_center_quantile)
            if nonlinearity == "sigmoid" else None
        ),
        normalization_shift=None,
        normalization_scale=None,
    )

    needs_reference_grid = normalize_range or nonlinearity == "sigmoid"

    if needs_reference_grid:
        _, _, _, _, X_ref = make_unit_square_grid(reference_grid_size)

    if nonlinearity == "sigmoid":
        # Centre each field's sigmoid transition using the quantile of the
        # underlying smooth plume score h(x), not the transformed field.
        H_ref = fields(X_ref, normalize=False, apply_nonlinearity=False)
        fields.sigmoid_shift = np.quantile(
            H_ref,
            sigmoid_center_quantile,
            axis=(1, 2),
        )

    if normalize_range:
        # Values after the optional nonlinearity, before min-max normalization.
        F_ref = fields(X_ref, normalize=False, apply_nonlinearity=True)

        min_values = F_ref.min(axis=(1, 2))
        max_values = F_ref.max(axis=(1, 2))

        ranges = max_values - min_values

        if np.any(ranges <= 1e-12):
            raise RuntimeError(
                "At least one sampled field is nearly constant, so it cannot "
                "be min-max normalized."
            )

        fields.normalization_shift = min_values
        fields.normalization_scale = ranges

    return fields


def sample_latent_pollution_field(seed=0, **kwargs):
    """
    Convenience wrapper for sampling a single latent field.

    Returns
    -------
    f_star : callable
        Function accepting X of shape (..., 2).
    metadata : dict
        Metadata for the sampled field.
    """
    fields = sample_latent_pollution_fields(
        n_fields=1,
        seed=seed,
        **kwargs,
    )

    def f_star(X):
        return fields(X, field_idx=0)

    metadata = fields.field_metadata(0)

    return f_star, metadata
