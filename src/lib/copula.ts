// Copula-built 2D populations. A joint distribution splits into two independent choices
// (Sklar's theorem): the shape of each coordinate on its own (its marginal) and how the
// coordinates are linked (the copula). Draw percentiles (U₁, U₂) from the copula, then
// turn each percentile into a value with that coordinate's quantile function.

import { randn, vecCov, type Vec, type Matrix, type ParentDistribution } from "@/lib/multivariate";

// Standard normal CDF, via the Numerical Recipes erfc (relative error < 1.2e-7, also in the tails)
export function normalCdf(x: number): number {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.5 * z);
  const erfc =
    t *
    Math.exp(
      -z * z - 1.26551223 +
        t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0 ? 1 - erfc / 2 : erfc / 2;
}

// Standard normal quantile (Acklam's rational approximation, relative error < 1.2e-9)
const ACKLAM_A = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
const ACKLAM_B = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
const ACKLAM_C = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
const ACKLAM_D = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];

export function normalQuantile(p: number): number {
  const [a, b, c, d] = [ACKLAM_A, ACKLAM_B, ACKLAM_C, ACKLAM_D];
  const tail = (q: number) =>
    (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  if (p < 0.02425) return tail(Math.sqrt(-2 * Math.log(p)));
  if (p > 1 - 0.02425) return -tail(Math.sqrt(-2 * Math.log(1 - p)));
  const q = p - 0.5;
  const r = q * q;
  return (
    ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
  );
}

const randExp = () => -Math.log(1 - Math.random());

// Gamma(shape, 1), Marsaglia–Tsang; shape < 1 uses the boost Gamma(a) = Gamma(a + 1)·U^(1/a)
function randGamma(shape: number): number {
  if (shape < 1) return randGamma(shape + 1) * Math.pow(Math.random(), 1 / shape);
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number, v: number;
    do {
      x = randn();
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = Math.random();
    if (u < 1 - 0.0331 * x ** 4) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

// Positive stable variable with Laplace transform exp(-t^α), 0 < α ≤ 1 (Kanter's representation)
function randPositiveStable(alpha: number): number {
  if (alpha >= 1) return 1;
  const theta = Math.PI * Math.random();
  const w = randExp();
  return (
    (Math.sin(alpha * theta) / Math.pow(Math.sin(theta), 1 / alpha)) *
    Math.pow(Math.sin((1 - alpha) * theta) / w, (1 - alpha) / alpha)
  );
}

export interface Marginal {
  value: string;
  label: string;
  // How the shape reads mid-sentence ("X₁ is …")
  name: string;
  description: string;
  quantile: (u: number) => number;
  mean: number; // NaN when the mean doesn't exist
  variance: number; // Infinity when the variance doesn't exist
  domain: [number, number];
  // Exact density of the mean of any number of draws, for marginals where averaging doesn't help
  meanPdf?: (x: number) => number;
}

export const marginals: Marginal[] = [
  {
    value: "normal",
    label: "Normal",
    name: "normal",
    description: "Bell-shaped, centred at 0",
    quantile: normalQuantile,
    mean: 0,
    variance: 1,
    domain: [-3.5, 3.5],
  },
  {
    value: "uniform",
    label: "Uniform",
    name: "uniform",
    description: "Flat between 0 and 1",
    quantile: (u) => u,
    mean: 0.5,
    variance: 1 / 12,
    domain: [-0.1, 1.1],
  },
  {
    value: "exponential",
    label: "Exponential",
    name: "exponential",
    description: "Right-skewed, long tail",
    quantile: (u) => -Math.log(1 - u),
    mean: 1,
    variance: 1,
    domain: [-0.3, 6],
  },
  {
    // Arcsine distribution: piles up at both ends of [0, 1]
    value: "u-shaped",
    label: "U-shaped",
    name: "U-shaped",
    description: "Most values near 0 or 1",
    quantile: (u) => Math.sin((Math.PI * u) / 2) ** 2,
    mean: 0.5,
    variance: 1 / 8,
    domain: [-0.1, 1.1],
  },
  {
    // The mean of n Cauchy draws is again Cauchy(0, 1), for every n: the CLT doesn't apply
    value: "cauchy",
    label: "Cauchy (heavy tails)",
    name: "Cauchy",
    description: "No mean or variance",
    quantile: (u) => Math.tan(Math.PI * (u - 0.5)),
    mean: NaN,
    variance: Infinity,
    domain: [-10, 10],
    meanPdf: (x) => 1 / (Math.PI * (1 + x * x)),
  },
];

export interface CopulaFamily {
  value: string;
  label: string;
  description: string;
  // Allowed Kendall's τ; the slider is disabled when both are 0
  tauMin: number;
  tauMax: number;
  // The family's own parameter for a given τ, for display
  parameter: (tau: number) => { symbol: string; value: number };
  // One pair of percentiles (U₁, U₂)
  sample: (tau: number) => Vec;
}

// Kendall's τ of a Frank copula with parameter θ: 1 − 4/θ + 4·D₁(θ)/θ, D₁ the Debye function
function frankTau(theta: number): number {
  if (Math.abs(theta) < 1e-6) return 0;
  const steps = 200;
  const h = theta / steps;
  const f = (t: number) => (Math.abs(t) < 1e-12 ? 1 : t / Math.expm1(t));
  let integral = f(0) + f(theta);
  for (let k = 1; k < steps; k++) integral += (k % 2 ? 4 : 2) * f(k * h);
  const debye = (integral * h) / 3 / theta;
  return 1 - 4 / theta + (4 * debye) / theta;
}

// τ(θ) is increasing, so invert it by bisection
function frankTheta(tau: number): number {
  if (Math.abs(tau) < 1e-9) return 0;
  let lo = -200, hi = 200;
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2;
    if (frankTau(mid) < tau) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

const claytonTheta = (tau: number) => (2 * tau) / (1 - tau);
const gumbelTheta = (tau: number) => 1 / (1 - tau);
const gaussianRho = (tau: number) => Math.sin((Math.PI * tau) / 2);

export const copulaFamilies: CopulaFamily[] = [
  {
    value: "independent",
    label: "Independent",
    description: "No link: knowing X₁ tells you nothing about X₂.",
    tauMin: 0,
    tauMax: 0,
    parameter: () => ({ symbol: "τ", value: 0 }),
    sample: () => [Math.random(), Math.random()],
  },
  {
    value: "gaussian",
    label: "Gaussian",
    description: "The link inside a bivariate normal. Symmetric, with no extra clustering in the corners.",
    tauMin: -0.9,
    tauMax: 0.9,
    parameter: (tau) => ({ symbol: "ρ", value: gaussianRho(tau) }),
    sample: (tau) => {
      const rho = gaussianRho(tau);
      const z1 = randn();
      const z2 = rho * z1 + Math.sqrt(1 - rho * rho) * randn();
      return [normalCdf(z1), normalCdf(z2)];
    },
  },
  {
    // Marshall–Olkin: given a shared Gamma(1/θ) "frailty" V, Uᵢ = (1 + Eᵢ/V)^(−1/θ). Works in any dimension.
    value: "clayton",
    label: "Clayton",
    description: "Tightly linked at the low end, loose at the high end (things that crash together).",
    tauMin: 0,
    tauMax: 0.9,
    parameter: (tau) => ({ symbol: "θ", value: claytonTheta(tau) }),
    sample: (tau) => {
      const theta = claytonTheta(tau);
      if (theta < 1e-9) return [Math.random(), Math.random()];
      const v = randGamma(1 / theta);
      return [0, 1].map(() => Math.pow(1 + randExp() / v, -1 / theta));
    },
  },
  {
    // Marshall–Olkin with a positive stable frailty: Uᵢ = exp(−(Eᵢ/S)^(1/θ)). Works in any dimension.
    value: "gumbel",
    label: "Gumbel",
    description: "Tightly linked at the high end, loose at the low end (extremes that peak together).",
    tauMin: 0,
    tauMax: 0.9,
    parameter: (tau) => ({ symbol: "θ", value: gumbelTheta(tau) }),
    sample: (tau) => {
      const alpha = 1 / gumbelTheta(tau);
      const s = randPositiveStable(alpha);
      return [0, 1].map(() => Math.exp(-Math.pow(randExp() / s, alpha)));
    },
  },
  {
    // Conditional inversion: U₁ uniform, then U₂ from the inverse of ∂C/∂u₁
    value: "frank",
    label: "Frank",
    description: "Symmetric like the Gaussian, but looser in the corners. Allows negative links.",
    tauMin: -0.9,
    tauMax: 0.9,
    parameter: (tau) => ({ symbol: "θ", value: frankTheta(tau) }),
    sample: (tau) => {
      const theta = frankTheta(tau);
      const u = Math.random();
      const w = Math.random();
      if (Math.abs(theta) < 1e-9) return [u, w];
      // Written as a ratio of two positive terms; the log1p form rounds to log(0) for large θ
      const a = (1 - w) * Math.exp(-theta * u);
      const v = (Math.log(w + a) - Math.log(w * Math.exp(-theta) + a)) / theta;
      return [u, Math.min(1, Math.max(0, v))];
    },
  },
];

export interface CopulaSpec {
  marginals: [string, string];
  family: string;
  tau: number;
}

export interface CopulaPopulation extends ParentDistribution {
  sampleUniforms: () => Vec;
  toPoint: (u: Vec) => Vec;
  // True when Cov(X₁, X₂) had to be estimated by simulation (no formula for this combination)
  covEstimated: boolean;
}

// Draws used to estimate Cov(X₁, X₂) when there's no closed form
const PILOT_SIZE = 200_000;
// Keeps quantile functions finite (e.g. −log(1 − u) at u = 1)
const U_EPS = 1e-12;

export const findMarginal = (value: string) => marginals.find((m) => m.value === value) ?? marginals[0];
export const findCopula = (value: string) => copulaFamilies.find((c) => c.value === value) ?? copulaFamilies[0];

const fmtTau = (tau: number) => tau.toFixed(2);

export function buildCopulaPopulation(spec: CopulaSpec): CopulaPopulation {
  const ms = spec.marginals.map(findMarginal);
  const family = findCopula(spec.family);
  const tau = Math.min(family.tauMax, Math.max(family.tauMin, spec.tau));

  const sampleUniforms = () => family.sample(tau);
  const toPoint = (u: Vec) => u.map((ui, i) => ms[i].quantile(Math.min(1 - U_EPS, Math.max(U_EPS, ui))));
  const sample = () => toPoint(sampleUniforms());

  // Variances come straight from the marginals; only the covariance depends on the copula
  const [v1, v2] = ms.map((m) => m.variance);
  let cross: number;
  let covEstimated = false;
  if (!Number.isFinite(v1) || !Number.isFinite(v2)) cross = NaN;
  else if (family.value === "independent" || tau === 0) cross = 0;
  else if (family.value === "gaussian" && ms.every((m) => m.value === "normal")) cross = gaussianRho(tau);
  else {
    cross = vecCov(Array.from({ length: PILOT_SIZE }, sample))[0][1];
    covEstimated = true;
  }
  const cov: Matrix = [
    [v1, cross],
    [cross, v2],
  ];

  const link =
    family.value === "independent"
      ? "with no link between them"
      : `linked by a ${family.label} copula with Kendall's τ = ${fmtTau(tau)}`;

  return {
    value: "copula",
    label: "Build your own (copula)",
    description: `X₁ is ${ms[0].name} and X₂ is ${ms[1].name}, ${link}.`,
    sample,
    mean: ms.map((m) => m.mean),
    cov,
    domain: [ms[0].domain, ms[1].domain],
    meanPdf: ms.map((m) => m.meanPdf),
    sampleUniforms,
    toPoint,
    covEstimated,
  };
}

// Sample Kendall's τ: (concordant − discordant pairs) / all pairs. O(n²), for checks only.
export function kendallTau(points: Vec[]): number {
  let score = 0;
  for (let i = 0; i < points.length; i++) {
    for (let j = i + 1; j < points.length; j++) {
      score += Math.sign((points[i][0] - points[j][0]) * (points[i][1] - points[j][1]));
    }
  }
  return score / ((points.length * (points.length - 1)) / 2);
}
