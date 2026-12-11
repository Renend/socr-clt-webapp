import { normalQuantile } from "./copula";
import { normalPdf } from "./multivariate";
import { hasFiniteVariance, populationMedian, type Params, type Population1D } from "./populations1d";

export interface BinLayout {
  lo: number;
  hi: number;
  bins: number;
}

// Bins for an integer-valued variable: edges at half-integers, grouping integers so there are at most maxBins
export function integerBins(min: number, max: number, maxBins = 60): BinLayout {
  const values = Math.round(max) - Math.round(min) + 1;
  const width = Math.ceil(values / maxBins);
  const bins = Math.ceil(values / width);
  const lo = Math.round(min) - 0.5;
  return { lo, hi: lo + bins * width, bins };
}

// Bins for the mean of n integer-valued draws. Such means lie on the lattice k/n, so each bin
// covers a whole number of lattice points; otherwise some bins would catch an extra point and spike.
export function latticeBins(lo: number, hi: number, n: number, targetBins = 40): BinLayout {
  const step = Math.max(1, Math.round(((hi - lo) / targetBins) * n)) / n;
  const start = (Math.floor(lo * n) - 0.5) / n;
  const bins = Math.max(1, Math.ceil((hi - start) / step));
  return { lo: start, hi: start + bins * step, bins };
}

export function quantileSorted(sorted: number[], p: number): number {
  if (sorted.length === 0) return NaN;
  const i = p * (sorted.length - 1);
  const k = Math.floor(i);
  const t = i - k;
  return k + 1 < sorted.length ? sorted[k] * (1 - t) + sorted[k + 1] * t : sorted[k];
}

export interface QQPoint {
  x: number; // standard normal quantile
  y: number; // standardized sample-mean quantile
}

// Normal Q–Q points for `values`, standardized with (v - center) / scale. At most maxPoints
// points are returned (evenly spaced in probability) so the chart stays fast with many samples.
export function normalQQ(values: number[], center: number, scale: number, maxPoints = 200): QQPoint[] {
  const m = values.length;
  if (m < 2 || !(scale > 0)) return [];
  const sorted = [...values].sort((a, b) => a - b);
  const k = Math.min(m, maxPoints);
  return Array.from({ length: k }, (_, i) => {
    const p = (i + 0.5) / k;
    // Quantile of the data at the same plotting position p = (j - 0.5) / m
    const y = quantileSorted(sorted, Math.min(1, Math.max(0, (p * m - 0.5) / (m - 1))));
    return { x: normalQuantile(p), y: (y - center) / scale };
  });
}

// Center and scale that don't need finite moments: median and IQR / 1.349 (the IQR of a standard normal)
export function robustCenterScale(values: number[]): { center: number; scale: number } {
  const sorted = [...values].sort((a, b) => a - b);
  const center = quantileSorted(sorted, 0.5);
  const scale = (quantileSorted(sorted, 0.75) - quantileSorted(sorted, 0.25)) / 1.349;
  return { center, scale };
}

// Axis range for a statistic when theory gives nothing to size it: simulate it up front and
// take the central 95%, padded on each side.
export function pilotDomain(simulate: () => number, pilot = 2000): [number, number] {
  const values = Array.from({ length: pilot }, simulate).sort((a, b) => a - b);
  const lo = quantileSorted(values, 0.025);
  const hi = quantileSorted(values, 0.975);
  const pad = 0.25 * (hi - lo || 1);
  return [lo - pad, hi + pad];
}

export type StatisticKey = "mean" | "median" | "variance" | "max";

export interface StatisticOption {
  value: StatisticKey;
  label: string;
  // Name used in sentences, singular and plural
  noun: string;
  plural: string;
  minSampleSize: number;
}

export const statisticOptions: StatisticOption[] = [
  { value: "mean", label: "Mean", noun: "mean", plural: "means", minSampleSize: 1 },
  { value: "median", label: "Median", noun: "median", plural: "medians", minSampleSize: 1 },
  { value: "variance", label: "Variance (s²)", noun: "variance", plural: "variances", minSampleSize: 2 },
  { value: "max", label: "Maximum", noun: "maximum", plural: "maxima", minSampleSize: 1 },
];

export const findStatistic = (value: string) => statisticOptions.find((s) => s.value === value) ?? statisticOptions[0];

export function sampleMean(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

// Sample SD with the n − 1 divisor (NaN for a single value)
export function sampleSd(xs: number[]): number {
  if (xs.length < 2) return NaN;
  const m = sampleMean(xs);
  let ss = 0;
  for (const x of xs) ss += (x - m) ** 2;
  return Math.sqrt(ss / (xs.length - 1));
}

export function computeStatistic(key: StatisticKey, xs: number[]): number {
  switch (key) {
    case "mean":
      return sampleMean(xs);
    case "median": {
      const s = [...xs].sort((a, b) => a - b);
      const mid = Math.floor(s.length / 2);
      return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
    }
    case "variance":
      return sampleSd(xs) ** 2;
    case "max": {
      let m = -Infinity;
      for (const x of xs) if (x > m) m = x;
      return m;
    }
  }
}

export interface StatisticTheory {
  // "normal": theory gives an approximate normal N(center, sd²); "exact": an exact non-normal
  // density; "none": no prediction (the statistic has no normal limit or it isn't known here)
  kind: "normal" | "exact" | "none";
  center: number; // NaN unless kind is "normal"
  sd: number;
  density: ((x: number) => number) | null;
  // Values of the statistic for an integer-valued population lie on multiples of 1/latticeDenom
  latticeDenom: number;
  explanation: string;
}

const none = (latticeDenom: number, explanation: string): StatisticTheory => ({
  kind: "none",
  center: NaN,
  sd: NaN,
  density: null,
  latticeDenom,
  explanation,
});

// What theory predicts for the sampling distribution of a statistic computed from n draws
export function statisticTheory(key: StatisticKey, pop: Population1D, p: Params, n: number): StatisticTheory {
  const m = pop.moments(p);
  switch (key) {
    case "mean": {
      if (hasFiniteVariance(m)) {
        const sd = Math.sqrt(m.variance / n);
        return {
          kind: "normal",
          center: m.mean,
          sd,
          density: (x) => normalPdf(x, m.mean, sd),
          latticeDenom: n,
          explanation: "CLT: the sample mean is approximately N(μ, σ²/n).",
        };
      }
      if (pop.meanDensity) {
        return {
          kind: "exact",
          center: NaN,
          sd: NaN,
          density: (x) => pop.meanDensity!(x, p, n),
          latticeDenom: n,
          explanation: "No finite variance, so no CLT. The red curve is the exact distribution of the mean, which does not narrow as n grows.",
        };
      }
      return none(n, "No finite variance, so the CLT makes no normal prediction. Watch for a skewed shape and stray extreme means.");
    }
    case "median": {
      if (pop.discrete || !pop.pdf) {
        return none(2, "For a discrete population the sample median sticks to a few values (whole and half numbers), so it has no normal limit.");
      }
      const med = populationMedian(pop, p);
      const f = pop.pdf(med, p);
      const sd = 1 / (2 * f * Math.sqrt(n));
      return {
        kind: "normal",
        center: med,
        sd,
        density: (x) => normalPdf(x, med, sd),
        latticeDenom: 1,
        explanation:
          "For large n the sample median is approximately N(m, 1 / (4 n f(m)²)), where m is the population median and f(m) the density there. This holds even when the mean doesn't exist.",
      };
    }
    case "variance": {
      const denom = n * (n - 1);
      if (n < 2) return none(1, "The sample variance needs n ≥ 2.");
      if (!Number.isFinite(m.exKurtosis) || !Number.isFinite(m.variance)) {
        return none(denom, "The sample variance averages squared deviations, so its CLT needs a finite fourth moment, which this population lacks.");
      }
      const sd = m.variance * Math.sqrt(2 / (n - 1) + m.exKurtosis / n);
      return {
        kind: "normal",
        center: m.variance,
        sd,
        density: (x) => normalPdf(x, m.variance, sd),
        latticeDenom: denom,
        explanation:
          "s² is an average of squared deviations, so the CLT applies to it too: approximately N(σ², σ⁴ (2/(n−1) + γ₂/n)). It is skewed for small n, so it converges more slowly than the mean.",
      };
    }
    case "max": {
      if (pop.discrete || !pop.pdf || !pop.cdf) {
        return none(1, "The maximum is not an average, so the CLT says nothing about it. Its distribution stays skewed however large n is.");
      }
      return {
        kind: "exact",
        center: NaN,
        sd: NaN,
        density: (x) => n * Math.pow(pop.cdf!(x, p), n - 1) * pop.pdf!(x, p),
        latticeDenom: 1,
        explanation:
          "The maximum is not an average, so the CLT says nothing about it. The red curve is its exact density n F(x)ⁿ⁻¹ f(x), which stays skewed (toward an extreme-value shape) however large n is.",
      };
    }
  }
}
