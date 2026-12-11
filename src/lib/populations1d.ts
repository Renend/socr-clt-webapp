import * as continuous from "./distributions/continuous";
import * as discrete from "./distributions/discrete";
import { normalCdf } from "./copula";
import { betaI, bisect, gammaP } from "./special";

export type Params = Record<string, number>;

export interface ParamSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
}

export interface Moments {
  mean: number;
  variance: number;
  // Excess kurtosis (0 for a normal); NaN or Infinity where the moment does not exist
  skewness: number;
  exKurtosis: number;
}

export type PopulationGroup = "Continuous" | "Discrete" | "Heavy tails (CLT caveats)";

export interface Population1D {
  value: string;
  label: string;
  group: PopulationGroup;
  description: (p: Params) => string;
  params: ParamSpec[];
  // Called after a parameter changes, to keep the set valid (e.g. a < b)
  constrain?: (p: Params, changed: string) => Params;
  sample: (p: Params) => number;
  moments: (p: Params) => Moments;
  // Range shown on the population chart
  domain: (p: Params) => [number, number];
  // Integer-valued populations: histograms use bins aligned to the integers
  discrete: boolean;
  // Exact density and CDF (continuous populations only): used for the median's large-n
  // prediction and the exact distribution of the sample maximum
  pdf?: (x: number, p: Params) => number;
  cdf?: (x: number, p: Params) => number;
  // Exact density of the sample mean of n draws, when it is known and not normal (Cauchy)
  meanDensity?: (x: number, p: Params, n: number) => number;
}

const NaNMoments = { skewness: NaN, exKurtosis: NaN };

const normal: Population1D = {
  value: "normal",
  label: "Normal",
  group: "Continuous",
  description: () => "Already bell-shaped, so the sample means are exactly normal for every n.",
  params: [
    { key: "mean", label: "Mean μ", min: -5, max: 5, step: 0.1, default: 0 },
    { key: "sd", label: "SD σ", min: 0.1, max: 5, step: 0.1, default: 1 },
  ],
  sample: (p) => continuous.normal.generate(p),
  pdf: (x, p) => continuous.normal.pdf!(x, p),
  cdf: (x, { mean, sd }) => normalCdf((x - mean) / sd),
  moments: ({ mean, sd }) => ({ mean, variance: sd * sd, skewness: 0, exKurtosis: 0 }),
  domain: ({ mean, sd }) => [mean - 4 * sd, mean + 4 * sd],
  discrete: false,
};

const uniform: Population1D = {
  value: "uniform",
  label: "Uniform",
  group: "Continuous",
  description: () => "Every value between a and b equally likely. Flat, with no peak, yet the means become normal quickly.",
  params: [
    { key: "a", label: "Lower bound a", min: -5, max: 5, step: 0.1, default: 0 },
    { key: "b", label: "Upper bound b", min: -5, max: 5, step: 0.1, default: 1 },
  ],
  constrain: (p, changed) => {
    const gap = 0.1;
    const r = (v: number) => Number(v.toFixed(2));
    if (p.b - p.a >= gap - 1e-9) return p;
    if (changed === "a") return { ...p, a: r(Math.min(p.a, 5 - gap)), b: r(Math.min(5, p.a + gap)) };
    return { ...p, a: r(Math.max(-5, p.b - gap)), b: r(Math.max(p.b, -5 + gap)) };
  },
  sample: (p) => continuous.uniform.generate(p),
  pdf: (x, p) => continuous.uniform.pdf!(x, p),
  cdf: (x, { a, b }) => Math.min(1, Math.max(0, (x - a) / (b - a))),
  moments: ({ a, b }) => ({ mean: (a + b) / 2, variance: (b - a) ** 2 / 12, skewness: 0, exKurtosis: -1.2 }),
  domain: ({ a, b }) => [a, b],
  discrete: false,
};

const exponential: Population1D = {
  value: "exponential",
  label: "Exponential",
  group: "Continuous",
  description: () => "Strongly right-skewed (skewness 2), so the means need a larger n before they look normal.",
  params: [{ key: "lambda", label: "Rate λ", min: 0.1, max: 5, step: 0.1, default: 1 }],
  sample: (p) => continuous.exponential.generate(p),
  pdf: (x, p) => continuous.exponential.pdf!(x, p),
  cdf: (x, { lambda }) => (x > 0 ? 1 - Math.exp(-lambda * x) : 0),
  moments: ({ lambda }) => ({ mean: 1 / lambda, variance: 1 / lambda ** 2, skewness: 2, exKurtosis: 6 }),
  domain: ({ lambda }) => [0, 7 / lambda],
  discrete: false,
};

const gamma: Population1D = {
  value: "gamma",
  label: "Gamma",
  group: "Continuous",
  description: ({ shape }) =>
    `Skewness 2/√k = ${(2 / Math.sqrt(shape)).toFixed(2)}. A small shape k gives a sharp spike near 0 and a long right tail.`,
  params: [
    { key: "shape", label: "Shape k", min: 0.2, max: 20, step: 0.1, default: 2 },
    { key: "scale", label: "Scale θ", min: 0.1, max: 5, step: 0.1, default: 1 },
  ],
  sample: (p) => continuous.gamma.generate(p),
  pdf: (x, p) => continuous.gamma.pdf!(x, p),
  cdf: (x, { shape, scale }) => gammaP(shape, x / scale),
  moments: ({ shape, scale }) => ({
    mean: shape * scale,
    variance: shape * scale * scale,
    skewness: 2 / Math.sqrt(shape),
    exKurtosis: 6 / shape,
  }),
  domain: ({ shape, scale }) => [0, shape * scale + 5 * Math.sqrt(shape) * scale + (shape < 1 ? 2 * scale : 0)],
  discrete: false,
};

const beta: Population1D = {
  value: "beta",
  label: "Beta",
  group: "Continuous",
  description: ({ alpha, beta }) =>
    alpha < 1 && beta < 1
      ? "With α and β below 1 the density is U-shaped: most values sit near 0 or 1, with few in the middle."
      : "Values between 0 and 1. Its shape changes with α and β: try both below 1 for a U shape.",
  params: [
    { key: "alpha", label: "Shape α", min: 0.2, max: 10, step: 0.1, default: 0.5 },
    { key: "beta", label: "Shape β", min: 0.2, max: 10, step: 0.1, default: 0.5 },
  ],
  sample: (p) => continuous.beta.generate(p),
  pdf: (x, p) => continuous.beta.pdf!(x, p),
  cdf: (x, { alpha, beta }) => betaI(alpha, beta, x),
  moments: ({ alpha: a, beta: b }) => {
    const s = a + b;
    return {
      mean: a / s,
      variance: (a * b) / (s * s * (s + 1)),
      skewness: (2 * (b - a) * Math.sqrt(s + 1)) / ((s + 2) * Math.sqrt(a * b)),
      exKurtosis: (6 * ((a - b) ** 2 * (s + 1) - a * b * (s + 2))) / (a * b * (s + 2) * (s + 3)),
    };
  },
  domain: () => [0, 1],
  discrete: false,
};

const logNormal: Population1D = {
  value: "logNormal",
  label: "Log-normal",
  group: "Continuous",
  description: () => "The exponential of a normal. Right-skewed, and the skew grows fast with σ, so the means converge slowly.",
  params: [
    { key: "mu", label: "Log-mean μ", min: -2, max: 2, step: 0.1, default: 0 },
    { key: "sigma", label: "Log-SD σ", min: 0.1, max: 1.5, step: 0.05, default: 0.75 },
  ],
  sample: (p) => continuous.logNormal.generate(p),
  pdf: (x, p) => continuous.logNormal.pdf!(x, p),
  cdf: (x, { mu, sigma }) => (x > 0 ? normalCdf((Math.log(x) - mu) / sigma) : 0),
  moments: ({ mu, sigma }) => {
    const w = Math.exp(sigma * sigma);
    return {
      mean: Math.exp(mu + (sigma * sigma) / 2),
      variance: (w - 1) * Math.exp(2 * mu + sigma * sigma),
      skewness: (w + 2) * Math.sqrt(w - 1),
      exKurtosis: w ** 4 + 2 * w ** 3 + 3 * w ** 2 - 6,
    };
  },
  domain: ({ mu, sigma }) => [0, Math.exp(mu + 2.576 * sigma)],
  discrete: false,
};

const laplace: Population1D = {
  value: "laplace",
  label: "Laplace",
  group: "Continuous",
  description: () => "Symmetric with a sharp peak and fatter tails than a normal (excess kurtosis 3).",
  params: [
    { key: "location", label: "Location", min: -5, max: 5, step: 0.1, default: 0 },
    { key: "scale", label: "Scale b", min: 0.1, max: 3, step: 0.1, default: 1 },
  ],
  sample: (p) => continuous.laplace.generate(p),
  pdf: (x, p) => continuous.laplace.pdf!(x, p),
  cdf: (x, { location, scale }) =>
    x < location ? 0.5 * Math.exp((x - location) / scale) : 1 - 0.5 * Math.exp(-(x - location) / scale),
  moments: ({ location, scale }) => ({ mean: location, variance: 2 * scale * scale, skewness: 0, exKurtosis: 3 }),
  domain: ({ location, scale }) => [location - 6 * scale, location + 6 * scale],
  discrete: false,
};

const bernoulli: Population1D = {
  value: "bernoulli",
  label: "Bernoulli (coin flip)",
  group: "Discrete",
  description: () =>
    "Each draw is 1 with probability p, otherwise 0, so a sample mean is a proportion. With small p or n the means stay lumpy and skewed.",
  params: [{ key: "p", label: "Success probability p", min: 0.01, max: 0.99, step: 0.01, default: 0.2 }],
  sample: (p) => discrete.bernoulli.generate(p),
  moments: ({ p }) => {
    const q = 1 - p;
    return { mean: p, variance: p * q, skewness: (q - p) / Math.sqrt(p * q), exKurtosis: (1 - 6 * p * q) / (p * q) };
  },
  domain: () => [0, 1],
  discrete: true,
};

const dieRoll: Population1D = {
  value: "dieRoll",
  label: "Die roll (1 to k)",
  group: "Discrete",
  description: ({ k }) => `A fair ${k}-sided die: each of 1 to ${k} equally likely.`,
  params: [{ key: "k", label: "Sides k", min: 2, max: 20, step: 1, default: 6 }],
  sample: ({ k }) => discrete.discreteUniform.generate({ a: 1, b: k }),
  moments: ({ k }) => ({
    mean: (k + 1) / 2,
    variance: (k * k - 1) / 12,
    skewness: 0,
    exKurtosis: (-6 * (k * k + 1)) / (5 * (k * k - 1)),
  }),
  domain: ({ k }) => [1, k],
  discrete: true,
};

const poisson: Population1D = {
  value: "poisson",
  label: "Poisson",
  group: "Discrete",
  description: ({ lambda }) =>
    `Counts of rare events with rate λ. Skewness 1/√λ = ${(1 / Math.sqrt(lambda)).toFixed(2)}: the smaller λ, the more skewed.`,
  params: [{ key: "lambda", label: "Rate λ", min: 0.2, max: 20, step: 0.1, default: 1 }],
  sample: (p) => discrete.poisson.generate(p),
  moments: ({ lambda }) => ({ mean: lambda, variance: lambda, skewness: 1 / Math.sqrt(lambda), exKurtosis: 1 / lambda }),
  domain: ({ lambda }) => [0, Math.ceil(lambda + 5 * Math.sqrt(lambda) + 2)],
  discrete: true,
};

const geometric: Population1D = {
  value: "geometric",
  label: "Geometric",
  group: "Discrete",
  description: () => "Number of failures before the first success, with success probability p. Right-skewed.",
  params: [{ key: "p", label: "Success probability p", min: 0.05, max: 0.95, step: 0.01, default: 0.3 }],
  sample: (p) => discrete.geometric.generate(p),
  moments: ({ p }) => {
    const q = 1 - p;
    return { mean: q / p, variance: q / (p * p), skewness: (2 - p) / Math.sqrt(q), exKurtosis: 6 + (p * p) / q };
  },
  domain: ({ p }) => [0, Math.ceil(Math.log(0.002) / Math.log(1 - p))],
  discrete: true,
};

const cauchyPdf = (x: number, loc: number, scale: number) => 1 / (Math.PI * scale * (1 + ((x - loc) / scale) ** 2));

const cauchy: Population1D = {
  value: "cauchy",
  label: "Cauchy (no mean)",
  group: "Heavy tails (CLT caveats)",
  description: () =>
    "Tails so heavy that the mean and variance do not exist, so the CLT does not apply. The mean of n Cauchy draws is again the same Cauchy: averaging never narrows it.",
  params: [
    { key: "location", label: "Location", min: -5, max: 5, step: 0.1, default: 0 },
    { key: "scale", label: "Scale γ", min: 0.1, max: 3, step: 0.1, default: 1 },
  ],
  sample: (p) => continuous.cauchy.generate(p),
  pdf: (x, { location, scale }) => cauchyPdf(x, location, scale),
  cdf: (x, { location, scale }) => 0.5 + Math.atan((x - location) / scale) / Math.PI,
  moments: () => ({ mean: NaN, variance: NaN, ...NaNMoments }),
  domain: ({ location, scale }) => [location - 10 * scale, location + 10 * scale],
  discrete: false,
  meanDensity: (x, { location, scale }) => cauchyPdf(x, location, scale),
};

const pareto: Population1D = {
  value: "pareto",
  label: "Pareto (power-law tail)",
  group: "Heavy tails (CLT caveats)",
  description: ({ alpha }) =>
    alpha <= 1
      ? "With α ≤ 1 the mean is infinite: sample means keep growing as rare huge values arrive. The CLT does not apply."
      : alpha <= 2
        ? "With 1 < α ≤ 2 the mean exists but the variance is infinite. Means do settle, but to a skewed stable law, not a normal."
        : "With α > 2 the variance is finite and the CLT applies, but the long tail makes convergence slow, especially for α < 4.",
  params: [
    { key: "alpha", label: "Tail index α", min: 0.8, max: 6, step: 0.1, default: 1.5 },
    { key: "scale", label: "Minimum xₘ", min: 0.5, max: 5, step: 0.1, default: 1 },
  ],
  sample: ({ alpha, scale }) => continuous.pareto.generate({ shape: alpha, scale }),
  pdf: (x, { alpha, scale }) => continuous.pareto.pdf!(x, { shape: alpha, scale }),
  cdf: (x, { alpha, scale }) => (x > scale ? 1 - Math.pow(scale / x, alpha) : 0),
  moments: ({ alpha: a, scale: xm }) => ({
    mean: a > 1 ? (a * xm) / (a - 1) : Infinity,
    variance: a > 2 ? (xm * xm * a) / ((a - 1) ** 2 * (a - 2)) : Infinity,
    skewness: a > 3 ? ((2 * (1 + a)) / (a - 3)) * Math.sqrt((a - 2) / a) : Infinity,
    exKurtosis: a > 4 ? (6 * (a ** 3 + a ** 2 - 6 * a - 2)) / (a * (a - 3) * (a - 4)) : Infinity,
  }),
  domain: ({ alpha, scale }) => [scale, scale * Math.pow(0.03, -1 / alpha)],
  discrete: false,
};

export const populations: Population1D[] = [
  normal,
  uniform,
  exponential,
  gamma,
  beta,
  logNormal,
  laplace,
  bernoulli,
  dieRoll,
  poisson,
  geometric,
  cauchy,
  pareto,
];

export const populationGroups: PopulationGroup[] = ["Continuous", "Discrete", "Heavy tails (CLT caveats)"];

export const findPopulation = (value: string) => populations.find((p) => p.value === value) ?? populations[0];

export const defaultParams = (pop: Population1D): Params =>
  Object.fromEntries(pop.params.map((s) => [s.key, s.default]));

// The CLT's normal prediction exists only when the population variance is finite
export const hasFiniteVariance = (m: Moments) => Number.isFinite(m.mean) && Number.isFinite(m.variance);

// Population median, found from the CDF (continuous populations only)
export function populationMedian(pop: Population1D, p: Params): number {
  if (!pop.cdf) return NaN;
  const cdf = (x: number) => pop.cdf!(x, p);
  let [lo, hi] = pop.domain(p);
  const width = hi - lo || 1;
  while (cdf(lo) > 0.5) lo -= width;
  while (cdf(hi) < 0.5) hi += width;
  return bisect(cdf, 0.5, lo, hi, 80);
}
