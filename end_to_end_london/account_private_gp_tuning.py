#!/usr/bin/env python3
r"""Account for private GP tuning, response centering and posterior sampling.

The public region is the *continuous*, implicit set

    Theta_pub = {ell,r,sigma > 0 in the optional public ranges:
                 eps_sample(ell,r,sigma;delta) <= eps0-margin},
    delta = n**(-1.1).

Membership uses the supplied dp_utils.py, model='generic', the unit-diagonal
refinements, kappa=exp(-sqrt(2)/ell), and eta=0. There is no hyperparameter grid.
--check ELL R SIGMA tests membership, including the optional range restrictions.

OPTIONAL PUBLIC RANGES
----------------------
Use --min-ell/--max-ell, --min-r/--max-r and --min-sigma/--max-sigma
(aliases --ell-min/--ell-max, etc.). All bounds are inclusive and in the GP's
fitting units. Defaults impose positivity only, with no finite upper bounds.
Equal positive endpoints fix a coordinate. The bounds must be public and fixed
before accessing the private data, or selected in a separately accounted step.

The ranges restrict both membership and the analytic envelope. Monotonicity of
the paper's sharp unit-diagonal tau gives a covariance interval. A sigma ceiling
also gives a necessary lower cost for a sampling witness, and positive sigma
and r floors cap the target mean term. The formulas are in RangeGeometry below.
These implications give a conservative relaxation of the restricted region;
they do not compute an exact maximum over the hyperparameter box. A bound need
not strictly improve the envelope by itself. Omitted ranges retain the previous
unrestricted calculation.

IMPORTANT DISTINCTION
---------------------
Membership is easy; a certified supremum over an unbounded continuous region
is a different problem. A local/global numerical maximiser alone does not give
an upper bound on that supremum. This script instead computes a conservative
uniform RDP envelope for the Gaussian sampling mechanisms in the entire region.
It can be looser than sup_theta of the supplied accountant's profile. It does
NOT claim to compute that supremum exactly, nor to find utility-optimal theta.

The envelope uses the covariance term and relative covariance bound underlying
the supplied tightened accountant. Adaptive interval subdivision bounds a
continuous two-variable maximum from above. At the iteration limit the current
upper enclosure is retained: a missed maximum cannot lower the reported bound.
Ordinary floating-point arithmetic has a small numerical safety allowance;
this is not a formal machine-verified interval-arithmetic implementation.

TUNER BEING ACCOUNTED FOR
-------------------------
At each of T updates draw a fresh, hidden, uniform size-m subset without
replacement, compute a gradient using ONLY that subset and the preceding DP
transcript, clip, and add isotropic Gaussian noise of SD --grad-noise-sd.

* --gradient-mode batch (default): clip the WHOLE minibatch gradient to norm C.
  Replacement sensitivity is 2*C. This permits a nonseparable minibatch GP
  marginal likelihood. Noise SD is measured after this clipping.
* --gradient-mode per-example-mean: average separately norm-C clipped record
  gradients; replacement sensitivity is 2*C/m. Use only for an objective with
  valid recordwise gradients. Noise SD is measured AFTER averaging.

The tuner must always output in Theta_pub. Restriction/projection into this
public set is postprocessing. This file ACCOUNTS for the tuner; it does not fit
a GP or implement SGD. Random reshuffling epochs are not assumed here.

Centering uses a=mean(clip(y,+/-M_aux))+Lap(2*M_aux/(n*epsilon_1)). For each fixed
a, transform records by clip(y-a,+/-M_Y), fit, and add a back to released paths.
No response rescaling is included. All design parameters are public/fixed.

CONTINUOUS UNIFORM ENVELOPE: DERIVATION
--------------------------------------
Put E=eps0-margin, c_d(a)=log((a-1)/a)-(log(d)+log(a))/(a-1), and

    psi_a(t) = -log(1-a*(a-1)*t*t/(1+t))/(2*(a-1)).

The attached bound for L paths has the form L*psi_a(t)+H_a(theta), where H_a
bounds the nonnegative Gaussian mean term, and t=tau_star(theta). Every member
of Theta_pub has a witness order w with

    L*psi_w(t)+H_w(theta)+c_d(w) <= E.

For Gaussian laws with both relative covariance ratios bounded by 1+t, their
EXACT mean terms satisfy H_exact_a <= R(a,w,t)*H_exact_w, where

    R = a/w * (1-(w-1)*t)/(1-(a-1)*t),  if a >= w;
        a/w * (1+w*t)/(1+a*t),           if a < w.

This follows by diagonalising the affine covariance mixture
M_a=(1-a)*Sigma_P+a*Sigma_Q. Eigenvalues of Sigma_P^(-1/2)*Sigma_Q*Sigma_P^(-1/2)
lie in [1/(1+t),1+t]. The ratio of quadratic forms is bounded by the largest
ratio (1+w*(v-1))/(1+a*(v-1)) over this interval. Thus a uniform sampling RDP
bound, for a below the uniform order cutoff, is

 B_a = sup_{t,u: J(t,u)>=0} [ L*psi_a(t) + R(a,1+1/u,t)*J(t,u) ],
 J(t,u) = E-c(u)-L*psi_(1+1/u)(t),
 c(u) = u*log(u)-(u+1)*log(1+u)-u*log(delta).

The witness coordinate u=1/(w-1) makes this domain compact: 0<=u<=U, 0<=t<u,
where c(U)=E on the increasing branch. Without range restrictions, feasibility
at fixed u is exactly t <= t_max(u), obtained by solving a quadratic. Optional
ranges further restrict t and require J to cover the necessary witness mean
cost; subdivision retains upper enclosures of this restricted relaxation.

B_a is a bound on the actual sampling RDP uniformly over Theta_pub, not an
exact optimisation of the numerical upper-bound formula in dp_utils.py. We
compose T*A_a(q,z)+LaplaceRDP_a(epsilon_1)+B_a at the SAME order, then convert.
The margin is only used to define the region; it is not subtracted a second
time from the final epsilon and does not guarantee total epsilon <= eps0.

Tuning: Wang, Balle & Kasiviswanathan (2019), Theorem 9 and Corollary 10:
https://proceedings.mlr.press/v89/wang19b/wang19b.pdf
Real-order interpolation is applied to (a-1)*RDP, not to RDP itself.

Requirements: Python >=3.10, numpy, scipy, and the attached tightened dp_utils.py.

Example:
  python account_private_gp_tuning.py --dp-utils dp_utils.py \
    --n 1000 --epsilon0 5 --steps 100 --batch-size 64 \
    --grad-clip 1 --grad-noise-sd 20 --M-aux 2 --epsilon-1 0.5 \
    --min-ell 0.2 --max-ell 2 --min-r 3 --max-r 20 \
    --min-sigma 0.1 --max-sigma 1 --check 1 3 1 \
    --out private_gp_accounting.json
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln, logsumexp


def padded_upper(x: float) -> float:
    """Small floating-point allowance, separate from optimisation accuracy."""
    if not math.isfinite(x):
        return x
    return math.nextafter(x + 2e-12 * (1.0 + abs(x)), math.inf)


def json_safe(value):
    """Strict JSON; infinities (for example a disabled tuner) become null."""
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


def load_accountant(path: Path):
    path = path.expanduser().resolve()
    spec = importlib.util.spec_from_file_location("gp_sampling_accountant", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load accountant: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = ("epsilon_for_delta", "rdp_bound_components", "tau_star",
                "v_n", "delta_n_generic", "psi_alpha_tight")
    if any(not hasattr(module, name) for name in required):
        raise ValueError("Use the attached tightened, unit-diagonal dp_utils.py")
    return module, path, hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class HyperparameterRanges:
    """Inclusive public bounds; zero lower bounds leave positivity unchanged."""
    min_ell: float = 0.0
    max_ell: float | None = None
    min_r: float = 0.0
    max_r: float | None = None
    min_sigma: float = 0.0
    max_sigma: float | None = None

    def __post_init__(self):
        for name in ("ell","r","sigma"):
            lo,hi=getattr(self,"min_"+name),getattr(self,"max_"+name)
            if not math.isfinite(lo) or lo<0 or (hi is not None and
                (not math.isfinite(hi) or hi<=0 or hi<lo)):
                raise ValueError(f"Invalid public range for {name}")

    @property
    def active(self):
        return any(getattr(self,"min_"+name)>0 or getattr(self,"max_"+name) is not None
                   for name in ("ell","r","sigma"))

    def violation(self,theta):
        for name,value in zip(("ell","r","sigma"),theta):
            lo,hi = getattr(self,"min_"+name),getattr(self,"max_"+name)
            if value < lo:
                return f"{name}={value:g} is below its public minimum {lo:g}"
            if hi is not None and value > hi:
                return f"{name}={value:g} exceeds its public maximum {hi:g}"
        return None

    def as_dict(self):
        return {name:getattr(self,name) for name in self.__dataclass_fields__}


class RangeGeometry:
    """Analytic consequences of the box, not a grid or a theta maximum.

    tau decreases with r and ell. For fixed tau, a(n+a)tau^2=g(1+n tau),
    where a=r^2 and g=1-kappa^2. The response-only replacement at a repeated
    input has exact mean RDP 2*L*w*M_Y^2/[sigma^2*a*(n+a)]. This lower-bounds
    the accountant's UNIFORM mean bound, not each neighbouring pair's mean.
    A sigma ceiling therefore imposes a necessary witness mean cost.

    A sigma floor and positive r floor also supply a uniform upper mean
    bound from the spectral sensitivity bound. All remain relaxations.
    """
    def __init__(self,ranges,n,L,M_Y):
        self.ranges,self.n,self.L,self.M_Y = ranges,n,L,M_Y
        self.active = ranges.active
        def tau(r,g):
            b=g/(r*r*(n+r*r));h=n*b/2
            return h+math.hypot(h,math.sqrt(b))
        self.gmax = (-math.expm1(-2*math.sqrt(2)/ranges.min_ell)
                     if ranges.min_ell>0 else 1.0)
        self.tau_floor = 0.0
        self.tau_ceiling = math.inf
        if ranges.max_r is not None and ranges.max_ell is not None:
            gmin=-math.expm1(-2*math.sqrt(2)/ranges.max_ell)
            self.tau_floor=max(0.0,tau(ranges.max_r,gmin)*(1-2e-12)-2e-14)
        if ranges.min_r>0:
            self.tau_ceiling=padded_upper(tau(ranges.min_r,self.gmax))
        self.floor_constant,self.floor_tau,self.cap_coefficient = 0.0,0.0,math.inf
        if ranges.max_sigma is not None:
            scale=2*L*M_Y*M_Y/ranges.max_sigma**2
            self.floor_tau=max(0.0,scale/self.gmax*(1-2e-12))
            if ranges.max_r is not None:
                a=ranges.max_r**2
                self.floor_constant=max(0.0,scale/(a*(n+a))*(1-2e-12))
        if ranges.min_r>0 and ranges.min_sigma>0:
            r=ranges.min_r;a=r*r;s=math.hypot(1,r)
            delta_upper=M_Y/r+(M_Y*math.sqrt(n-1)/r)/s/(s+r)
            v_over_a=(a+(n-1)*self.gmax)/(a*(a+n-1))
            self.cap_coefficient=padded_upper(L*(1+v_over_a)*delta_upper**2/(2*ranges.min_sigma**2))

    @property
    def mean_floor_active(self):
        return self.floor_constant>0 or self.floor_tau>0

    def mean_floor(self,tau):
        return max(self.floor_constant,self.floor_tau*tau*tau/(1+self.n*tau))

    def mean_cap(self,alpha,tau):
        if not math.isfinite(self.cap_coefficient):
            return math.inf
        margin=1-(alpha-1)*tau
        return alpha*self.cap_coefficient/margin if margin>0 else math.inf

    def describe(self):
        return {"tau_floor":self.tau_floor,"tau_ceiling":self.tau_ceiling,
                "mean_floor_constant":self.floor_constant,"mean_floor_tau_coefficient":self.floor_tau,
                "mean_upper_coefficient":self.cap_coefficient,
                "scope":"Analytically restricted continuous envelope; not an exact maximum over the box"}


@dataclass(frozen=True)
class SamplingRegion:
    accountant: object
    n: int
    delta: float
    epsilon_cap: float
    L: int = 1
    M_Y: float = 1.0
    ranges: HyperparameterRanges | None = None

    def evaluate(self, ell: float, r: float, sigma: float) -> dict:
        if any(not math.isfinite(x) or x <= 0 for x in (ell, r, sigma)):
            raise ValueError("ell, r and sigma must be finite and positive")
        violation=self.ranges.violation((ell,r,sigma)) if self.ranges else None
        if violation:
            return {"ell":ell,"r":r,"sigma":sigma,"sampling_epsilon":None,
                    "in_Theta_pub":False,"witness_alpha":None,
                    "membership_status":"outside_hyperparameter_ranges","reason":violation}
        result = self.accountant.epsilon_for_delta(
            n=self.n, r=r, kappa=math.exp(-math.sqrt(2.0) / ell), sigma=sigma,
            L=self.L, delta=self.delta, model="generic", M_Y=self.M_Y,
            eta=0.0, return_details=True,
        )
        eps = float(result["Epsilon"])
        return {"ell": ell, "r": r, "sigma": sigma,
                "sampling_epsilon": eps,
                "in_Theta_pub": bool(eps <= self.epsilon_cap),
                "witness_alpha": float(result["OptimalAlpha"])}

    def contains(self, theta: tuple[float, float, float]) -> bool:
        """Direct, data-independent membership oracle; no grid."""
        return self.evaluate(*theta)["in_Theta_pub"]

    def rdp(self, alpha: float, theta: tuple[float, float, float]) -> float:
        """The supplied paper bound at a specified point, for diagnostics."""
        ell, r, sigma = theta
        kappa = math.exp(-math.sqrt(2.0) / ell)
        sensitivity = self.accountant.delta_n_generic(
            self.n, r, kappa, self.M_Y, unit_diagonal=True,
        )
        covariance, mean = self.accountant.rdp_bound_components(
            alpha=alpha, v=self.accountant.v_n(self.n, r, kappa),
            r=r, sigma=sigma, sensitivity=sensitivity, eta=0.0,
            n=self.n, kappa=kappa, model="generic", M_Y=self.M_Y,
        )
        return self.L * (covariance + mean)


def laplace_rdp(alpha: float, epsilon: float) -> float:
    """Exact RDP of sensitivity / Laplace-scale = epsilon."""
    if alpha <= 1 or epsilon < 0:
        raise ValueError("Require alpha>1 and epsilon>=0")
    if epsilon == 0:
        return 0.0
    if epsilon < 1e-5:
        # Avoid subtracting two O(epsilon) terms to obtain O(epsilon^2).
        # The pure-DP -> zCDP bound gives this conservative fallback.
        return alpha * epsilon * epsilon / 2.0
    s = alpha - 1.0
    # logsumexp in a form that avoids overflow at large alpha*epsilon.
    correction = math.log1p(s / (2.0 * alpha - 1.0)
                            * math.expm1(-(2.0 * alpha - 1.0) * epsilon))
    return max(0.0, epsilon + correction / s)


class WangTuning:
    """Theorem 9, Gaussian base mechanism, replace-one adjacency."""

    def __init__(self, n, steps, batch_size, clip, noise_sd, gradient_mode):
        self.steps = steps
        self.q = batch_size / n
        self.sensitivity = 2.0 * clip
        if gradient_mode == "per-example-mean":
            self.sensitivity /= batch_size
        self.z = (noise_sd / self.sensitivity
                  if self.sensitivity > 0 else math.inf)

    @lru_cache(maxsize=2048)
    def integer_rdp(self, order: int) -> float:
        if order <= 1 or self.steps == 0 or math.isinf(self.z):
            return 0.0
        inverse_z2 = 1.0 / (self.z * self.z)
        base = 0.5 * order * inverse_z2
        if self.q == 1.0:
            return base
        # A_2 = min(4*(exp(1/z^2)-1), 2*exp(1/z^2)).
        log_expm1 = (math.log(math.expm1(inverse_z2)) if inverse_z2 < 50
                     else inverse_z2 + math.log1p(-math.exp(-inverse_z2)))
        log_a2 = min(math.log(4.0) + log_expm1,
                     math.log(2.0) + inverse_z2)
        log_q = math.log(self.q)
        terms = [math.log(order * (order - 1) / 2.0) + 2 * log_q + log_a2]
        if order >= 3:
            j = np.arange(3, order + 1, dtype=float)
            log_choose = gammaln(order + 1) - gammaln(j + 1) - gammaln(order - j + 1)
            terms.extend(log_choose + j * log_q + math.log(2.0)
                         + 0.5 * j * (j - 1) * inverse_z2)
        log_moment = float(np.logaddexp(0.0, logsumexp(terms)))
        return min(base, log_moment / (order - 1))

    def rdp(self, alpha: float) -> float:
        if self.steps == 0 or math.isinf(self.z):
            return 0.0
        base = alpha / (2.0 * self.z * self.z)
        if self.q == 1.0 or alpha > 4096:
            # Above the summation limit use a valid Gaussian base bound.
            return self.steps * base
        lo = math.floor(alpha)
        hi = lo + 1
        weight = alpha - lo
        k_lo = (lo - 1) * self.integer_rdp(lo) if lo > 1 else 0.0
        k_hi = (hi - 1) * self.integer_rdp(hi)
        interpolated = ((1 - weight) * k_lo + weight * k_hi) / (alpha - 1)
        return self.steps * min(base, interpolated)


def conversion(alpha: float, delta: float) -> float:
    """Improved RDP-to-DP conversion's additive term."""
    return math.log1p(-1.0 / alpha) - (math.log(delta) + math.log(alpha)) / (alpha - 1)


def covariance_rdp(alpha: float, tau: float) -> float:
    """Same rank-two covariance term as psi_alpha_tight in dp_utils.py."""
    if tau <= 0:
        return 0.0
    if (alpha - 1) * tau >= 1:
        return math.inf
    s = alpha - 1.0
    beta = s * tau
    # Factor 1-alpha*(alpha-1)*tau^2/(1+tau) stably near its zero.
    if beta > 0.5:
        log_argument = math.log1p(-beta) + math.log1p(beta / (1 + tau))
    else:
        log_argument = math.log1p(-beta * (beta + tau) / (1 + tau))
    return -log_argument / (2.0 * s)


class ContinuousEnvelope:
    """Upper enclosures of continuous maxima, never a sampled-point maximum."""

    def __init__(self, epsilon_cap, delta, L, tolerance=2e-4, max_boxes=20000, geometry=None):
        self.E, self.delta, self.L = epsilon_cap, delta, L
        self.tolerance, self.max_boxes = tolerance, max_boxes
        self.geometry=geometry
        self.tau_floor=geometry.tau_floor if geometry else 0.0
        self.log_delta = math.log(delta)
        self.u_at_min_c = delta / (1 - delta)
        right = max(1.0, epsilon_cap)
        while self.c(right) < epsilon_cap:
            right *= 2.0
        root = brentq(lambda u: self.c(u) - epsilon_cap,
                      self.u_at_min_c, right, xtol=1e-14)
        # Enlarge rather than accidentally shrink the continuous witness domain.
        self.U = padded_upper(root)
        self.tau_lower, self.tau_upper, self.tau_iterations = self._enclose_tau_max()
        if self.tau_upper < self.tau_floor:
            raise ValueError("The public ranges exclude every feasible witness")
        self.cache = {}

    def c(self, u: float) -> float:
        if u <= 0:
            return 0.0
        return u * math.log(u) - (1 + u) * math.log1p(u) - u * self.log_delta

    def c_lower(self, left, right):
        u = min(right, max(left, self.u_at_min_c))
        return self.c(u) - 2e-12 * (1 + abs(self.c(u)))

    def _covariance_tau_boundary(self, u):
        if u <= 0:
            return 0.0
        budget = max(0.0, self.E - self.c(u))
        A = (u * u / (1 + u)) * -math.expm1(-2 * budget / (self.L * u))
        return min(u, 0.5 * (A + math.sqrt(A * A + 4 * A)))

    def _mean_floor(self,tau):
        return self.geometry.mean_floor(tau) if self.geometry else 0.0

    def _mean_cap(self,alpha,tau):
        return self.geometry.mean_cap(alpha,tau) if self.geometry else math.inf

    def _witness_cost(self,u,tau):
        if tau>=u:
            return math.inf
        w=1+1/u
        return self.L*covariance_rdp(w,tau)+w*self._mean_floor(tau)

    def _root_proposal(self,u,budget,cap):
        if not self.geometry or not self.geometry.mean_floor_active:
            return cap
        if self._witness_cost(u,0)>=budget:
            return 0.0
        if self._witness_cost(u,cap)<=budget:
            return cap
        return brentq(lambda t:self._witness_cost(u,t)-budget,0.0,cap,
                      xtol=1e-14,rtol=1e-13)

    def tau_boundary(self,u):
        cap=self._covariance_tau_boundary(u)
        if not self.geometry or not self.geometry.active:
            return cap
        cap=min(cap,self.geometry.tau_ceiling)
        if u<=0 or cap<self.tau_floor:
            return 0.0
        budget=self.E-self.c(u)
        if self._witness_cost(u,self.tau_floor)>budget:
            return 0.0
        root=self._root_proposal(u,budget,cap)
        point=max(self.tau_floor,root*(1-1e-12))
        return point if self._witness_cost(u,point)<=budget else self.tau_floor

    @lru_cache(maxsize=100000)
    def tau_interval_upper(self, left, right):
        budget_upper = max(0.0, self.E - self.c_lower(left, right))
        exponential_factor = (1.0 if left <= 0 else
                              -math.expm1(-2 * budget_upper / (self.L * left)))
        A = right * right / (1 + right) * exponential_factor
        cap=padded_upper(min(right, 0.5 * (A + math.sqrt(A * A + 4 * A))))
        if not self.geometry or not self.geometry.active:
            return cap
        cap=min(cap,self.geometry.tau_ceiling)
        if cap<self.tau_floor or self.tau_floor>=right:
            return -math.inf
        if self._witness_cost(right,self.tau_floor)>budget_upper:
            return -math.inf
        root=self._root_proposal(right,budget_upper,min(cap,math.nextafter(right,0.0)))
        return min(cap,padded_upper(root))

    def _enclose_tau_max(self):
        result = minimize_scalar(lambda u: -self.tau_boundary(u), method="bounded",
                                 bounds=(0.0, self.U), options={"xatol": 1e-13})
        best = max(0.0, -float(result.fun))
        initial=self.tau_interval_upper(0,self.U)
        if initial<0:
            raise ValueError("The public ranges exclude every feasible witness")
        heap = [(-initial, 0.0, self.U)]
        iterations = 0
        for iterations in range(self.max_boxes):
            upper = max(best, -heap[0][0])
            # Tau enclosure needs extra accuracy near the common order cutoff.
            if upper - best <= min(1e-8, self.tolerance * 0.01) * max(1, best):
                break
            _, left, right = heapq.heappop(heap)
            mid = (left + right) * 0.5
            if not left < mid < right:
                heapq.heappush(heap, (-upper, left, right))
                break
            best = max(best, self.tau_boundary(mid))
            for lo, hi in ((left, mid), (mid, right)):
                bound = self.tau_interval_upper(lo, hi)
                if bound >= best:
                    heapq.heappush(heap, (-bound, lo, hi))
            if not heap:
                if best==0:
                    raise ValueError("The public ranges exclude every feasible witness")
                return best, padded_upper(best), iterations + 1
        return best, padded_upper(max(best, -heap[0][0])), iterations + 1

    @staticmethod
    def ratio(alpha, u, tau):
        """R(alpha,w,tau) in u=1/(w-1); increases in u and tau."""
        if u <= 0:
            return alpha * tau / (1 + alpha * tau)
        if u * (alpha - 1) >= 1:
            margin = 1 - (alpha - 1) * tau
            if margin <= 0:
                return math.inf
            return alpha * max(0.0, u - tau) / ((1 + u) * margin)
        return alpha * (u / (1 + u) + tau) / (1 + alpha * tau)

    def value(self, alpha, u, tau):
        if u <= 0:
            return 0.0
        if tau >= u or tau < self.tau_floor:
            return -math.inf
        remaining = self.E - self.c(u) - self.L * covariance_rdp(1 + 1/u, tau)
        if remaining < (1+1/u)*self._mean_floor(tau)-1e-10:
            return -math.inf
        return (self.L * covariance_rdp(alpha, tau)
                + min(self.ratio(alpha, u, tau) * max(0, remaining),self._mean_cap(alpha,tau)))

    def box_upper(self, alpha, box):
        u_lo, u_hi, t_lo, t_hi = box
        t_hi = min(t_hi, u_hi, self.tau_interval_upper(u_lo, u_hi))
        if u_hi <= 0 or t_lo > t_hi:
            return -math.inf
        min_c = self.c_lower(u_lo, u_hi)
        min_cov = self.L * covariance_rdp(1 + 1/u_hi, t_lo)
        remaining_upper = self.E - min_c - min_cov
        if remaining_upper < (1+1/u_hi)*self._mean_floor(t_lo):
            return -math.inf
        upper = (self.L * covariance_rdp(alpha, t_hi)
                 + min(self.ratio(alpha, u_hi, t_hi) * remaining_upper,self._mean_cap(alpha,t_hi)))
        return padded_upper(upper)

    def rdp(self, alpha):
        if alpha in self.cache:
            return self.cache[alpha]
        if alpha <= 1 or (alpha - 1) * self.tau_upper >= 1:
            return {"upper": math.inf, "lower": math.nan, "gap": math.inf,
                    "boxes": 0, "tolerance_reached": False}
        root = (0.0, self.U, self.tau_floor, self.tau_upper)
        root_bound=self.box_upper(alpha,root)
        if not math.isfinite(root_bound):
            raise ValueError("The public ranges exclude every feasible witness")
        best = 0.0
        serial = 0
        heap = [(-root_bound, serial, root)]
        iterations = 0
        for iterations in range(self.max_boxes):
            upper = max(best, -heap[0][0])
            if upper - best <= self.tolerance * max(1.0, best):
                break
            _, _, box = heapq.heappop(heap)
            u_lo, u_hi, t_lo, t_hi = box
            u_mid = (u_lo + u_hi) * 0.5
            t_cap = self.tau_boundary(u_mid)
            if t_cap >= t_lo:
                candidate_t = min((t_lo + t_hi) * 0.5, t_cap)
                best = max(best, self.value(alpha, u_mid, candidate_t))
            # Split the longer normalised side, not a predetermined grid.
            split_u = (u_hi-u_lo)/self.U >= (t_hi-t_lo)/max(self.tau_upper-self.tau_floor,1e-300)
            if split_u:
                children = ((u_lo, u_mid, t_lo, t_hi), (u_mid, u_hi, t_lo, t_hi))
                splittable = u_lo < u_mid < u_hi
            else:
                mid = (t_lo+t_hi) * 0.5
                children = ((u_lo, u_hi, t_lo, mid), (u_lo, u_hi, mid, t_hi))
                splittable = t_lo < mid < t_hi
            if not splittable:
                serial += 1
                heapq.heappush(heap, (-upper, serial, box))
                break
            for child in children:
                bound = self.box_upper(alpha, child)
                if bound >= best:
                    serial += 1
                    heapq.heappush(heap, (-bound, serial, child))
            if not heap:
                break
        upper = padded_upper(max(best, -heap[0][0] if heap else best))
        gap = max(0.0, upper-best)
        result = {"upper": upper, "lower": best, "gap": gap,
                  "boxes": iterations + 1,
                  "tolerance_reached": gap <= self.tolerance*max(1, best)}
        self.cache[alpha] = result
        return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dp-utils", type=Path, default=Path("dp_utils.py"))
    parser.add_argument("--n", type=int, required=True, help="Full private dataset size")
    parser.add_argument("--epsilon0", type=float, default=5.0)
    parser.add_argument("--region-margin", type=float, default=1.0)
    parser.add_argument("--L", type=int, default=1)
    parser.add_argument("--M-Y", dest="M_Y", type=float, default=1.0)
    for name in ("ell","r","sigma"):
        parser.add_argument(f"--min-{name}",f"--{name}-min",dest=f"min_{name}",type=float,default=0.0,
                            help=f"Public inclusive lower {name} bound; default: positivity only")
        parser.add_argument(f"--max-{name}",f"--{name}-max",dest=f"max_{name}",type=float,
                            help=f"Public inclusive upper {name} bound; default: unbounded")
    parser.add_argument("--steps", "--T", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-noise-sd", type=float, default=20.0)
    parser.add_argument("--gradient-mode", choices=("batch", "per-example-mean"), default="batch")
    parser.add_argument("--M-aux", dest="M_aux", type=float)
    parser.add_argument("--epsilon-1", type=float, default=0.5)
    parser.add_argument("--no-centering", action="store_true")
    parser.add_argument("--check", nargs=3, type=float, action="append", default=[],
                        metavar=("ELL", "R", "SIGMA"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--profile-tol", type=float, default=2e-4)
    parser.add_argument("--max-boxes", type=int, default=20000)
    parser.add_argument("--alpha", type=float, help="Evaluate at this fixed order instead of minimising")
    parser.add_argument("--out", type=Path, help="Optional JSON output")
    args = parser.parse_args()
    try:
        HyperparameterRanges(**{key:getattr(args,key) for key in HyperparameterRanges.__dataclass_fields__})
    except ValueError as exc:
        parser.error(str(exc))
    public_floats = (args.epsilon0, args.region_margin, args.M_Y, args.grad_clip,
                     args.grad_noise_sd, args.epsilon_1, args.profile_tol)
    if any(not math.isfinite(x) for x in public_floats):
        parser.error("Public numeric parameters must be finite")
    if args.M_aux is not None and not math.isfinite(args.M_aux):
        parser.error("M-aux must be finite")
    if args.alpha is not None and not math.isfinite(args.alpha):
        parser.error("alpha must be finite")
    if args.n < 2 or args.L < 1 or args.M_Y <= 0:
        parser.error("Require n>=2, L>=1, M_Y>0")
    if not 0 <= args.region_margin < args.epsilon0:
        parser.error("Require 0<=region-margin<epsilon0")
    if not args.check_only:
        if args.steps < 0 or not 1 <= args.batch_size <= args.n:
            parser.error("Require steps>=0 and 1<=batch-size<=n")
        if args.grad_clip < 0 or (args.steps and args.grad_noise_sd <= 0):
            parser.error("Require grad-clip>=0 and positive noise SD for tuning")
        if not args.no_centering and (args.M_aux is None or args.M_aux <= 0 or args.epsilon_1 <= 0):
            parser.error("Centering requires positive --M-aux and --epsilon-1")
        if args.profile_tol <= 0 or args.max_boxes < 1:
            parser.error("Require positive profile-tol and max-boxes")
    if args.check_only and not args.check:
        parser.error("--check-only needs at least one --check ELL R SIGMA")
    return args


def main():
    args = parse_args()
    accountant, source_path, source_hash = load_accountant(args.dp_utils)
    delta = args.n**(-1.1)
    cap = args.epsilon0 - args.region_margin
    ranges=HyperparameterRanges(**{key:getattr(args,key) for key in HyperparameterRanges.__dataclass_fields__})
    geometry=RangeGeometry(ranges,args.n,args.L,args.M_Y)
    region = SamplingRegion(accountant, args.n, delta, cap, args.L, args.M_Y,ranges)
    print(f"n={args.n} | delta=n^(-1.1)={delta:.12g} | L={args.L}")
    print(f"Theta_pub = {{ell,r,sigma>0: sampling epsilon <= {cap:.8g}}}")
    if ranges.active:
        print("  Intersected with public continuous ranges:",ranges.as_dict())
        print(f"  Implied tau range: [{geometry.tau_floor:.9g}, {geometry.tau_ceiling:.9g}]")
    print("Kernel: 2D exponential, kappa=exp(-sqrt(2)/ell), eta=0; generic bounded responses")
    print(f"Sampling accountant: {getattr(accountant, 'ACCOUNTANT_VERSION', 'unversioned')}")
    print(f"Accountant SHA256: {source_hash}")
    checks = []
    for theta in args.check:
        check = region.evaluate(*theta)
        checks.append(check)
        eps_text=f"{check['sampling_epsilon']:.9g}" if check['sampling_epsilon'] is not None else "not evaluated"
        print(f"  ell={theta[0]:g}, r={theta[1]:g}, sigma={theta[2]:g}: "
              f"sampling epsilon={eps_text}, "
              f"in Theta_pub={check['in_Theta_pub']}")
        if check.get("reason"):
            print("   ",check['reason'])
    output = {"n": args.n, "delta": delta, "epsilon0": args.epsilon0,
              "region_sampling_epsilon_cap": cap, "L": args.L, "M_Y": args.M_Y,
              "region": "positive ell,r,sigma in the public ranges with sampling certificate <= cap",
              "hyperparameter_ranges":ranges.as_dict(),"range_geometry":geometry.describe(),
              "sampling_accountant_path": str(source_path),
              "sampling_accountant_sha256": source_hash, "checks": checks}
    if not args.check_only:
        tuning = WangTuning(args.n, args.steps, args.batch_size, args.grad_clip,
                            args.grad_noise_sd, args.gradient_mode)
        epsilon_1 = 0.0 if args.no_centering else args.epsilon_1
        mean_scale = None if args.no_centering else 2*args.M_aux/(args.n*epsilon_1)
        print(f"Tuning: T={args.steps}, batch={args.batch_size}, q={tuning.q:.8g}, "
              f"gradient mode={args.gradient_mode}, sensitivity={tuning.sensitivity:.8g}, "
              f"noise SD={args.grad_noise_sd:.8g}, z={tuning.z:.8g}")
        if args.no_centering:
            print("Private centering: disabled")
        else:
            print(f"Private centering: epsilon_1={epsilon_1:.8g}, M_aux={args.M_aux:.8g}, "
                  f"Laplace mean-noise scale={mean_scale:.9g}")
        print("Building a conservative continuous uniform sampling envelope...", flush=True)
        envelope = ContinuousEnvelope(cap, delta, args.L, args.profile_tol, args.max_boxes,geometry)
        print(f"  Uniform covariance tau maximum in [{envelope.tau_lower:.9g}, "
              f"{envelope.tau_upper:.9g}]; safe orders: 1<alpha<{1+1/envelope.tau_upper:.9g}")
        last_progress = [time.monotonic()]

        def assess(alpha):
            alpha = float(alpha)
            profile = envelope.rdp(alpha)
            sampling = profile["upper"]
            tune = tuning.rdp(alpha)
            center = laplace_rdp(alpha, epsilon_1)
            epsilon = max(0.0, padded_upper(sampling + tune + center + conversion(alpha, delta)))
            if time.monotonic() - last_progress[0] > 8:
                print(f"  alpha={alpha:.7g}: combined epsilon upper bound={epsilon:.9g}", flush=True)
                last_progress[0] = time.monotonic()
            return {"alpha": alpha, "epsilon_upper": epsilon,
                    "sampling_rdp_upper": sampling, "tuning_rdp": tune,
                    "centering_rdp": center, "sampling_envelope": profile}

        if args.alpha is not None:
            if not 1 < args.alpha < 1 + 1/envelope.tau_upper:
                raise ValueError("--alpha must be inside the reported uniform safe order range")
            result = assess(args.alpha)
        else:
            evaluated = []

            def objective(fraction):
                result = assess(1 + fraction/envelope.tau_upper)
                evaluated.append(result)
                return result["epsilon_upper"]

            optimum = minimize_scalar(objective, bounds=(1e-5, 1-1e-5), method="bounded",
                                      options={"xatol": 2e-5, "maxiter": 50})
            # Any evaluated order provides a bound; an imperfect minimum is safe.
            objective(float(optimum.x))
            result = min(evaluated, key=lambda row: row["epsilon_upper"])
        print("\nCombined guarantee (conservative uniform bound, not a numerical maximum over theta)")
        print(f"  epsilon <= {result['epsilon_upper']:.10g}, delta = {delta:.12g}")
        print(f"  At alpha={result['alpha']:.10g}: sampling RDP <= {result['sampling_rdp_upper']:.9g}, "
              f"tuning RDP <= {result['tuning_rdp']:.9g}, centering RDP = {result['centering_rdp']:.9g}")
        profile = result["sampling_envelope"]
        print(f"  Continuous envelope enclosure gap: {profile['gap']:.6g}; "
              f"tolerance reached: {profile['tolerance_reached']}")
        print(f"  Target epsilon0={args.epsilon0:g}: "
              + ("CERTIFIED" if result['epsilon_upper'] <= args.epsilon0 else "not certified by this bound"))
        print("  The region margin does not itself guarantee the final total budget.")
        for check, theta in zip(checks, args.check):
            if check.get("membership_status")!="outside_hyperparameter_ranges":
                check["sampling_rdp_at_combined_alpha"] = region.rdp(result["alpha"], tuple(theta))
        output.update({"method": "conservative uniform Gaussian envelope over the continuous region intersected with public ranges",
                       "not_an_exact_supremum_of_dp_utils_formula": True,
                       "T": args.steps, "batch_size": args.batch_size,
                       "gradient_mode": args.gradient_mode, "gradient_clip": args.grad_clip,
                       "gradient_noise_sd": args.grad_noise_sd,
                       "replacement_gradient_sensitivity": tuning.sensitivity,
                       "sampling_fraction": tuning.q, "noise_multiplier": tuning.z,
                       "centering_epsilon_1": epsilon_1, "M_aux": args.M_aux,
                       "centering_laplace_scale": mean_scale,
                       "tau_upper": envelope.tau_upper, "result": result,
                       "target_certified": result["epsilon_upper"] <= args.epsilon0})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(json_safe(output), indent=2, allow_nan=False) + "\n")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, OverflowError) as exc:
        sys.exit(f"Error: {exc}")
