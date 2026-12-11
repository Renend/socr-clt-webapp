import { useState, useCallback, useRef, useEffect, useMemo, useReducer } from "react";
import {
  ComposedChart,
  ScatterChart,
  Scatter,
  Bar,
  Line,
  ReferenceDot,
  ReferenceLine,
  XAxis,
  YAxis,
  CartesianGrid,
  ResponsiveContainer,
} from "recharts";
import { toast } from "sonner";
import AppShell from "@/components/AppShell";
import SimulationControls, { SliderField } from "@/components/SimulationControls";
import ChartCard from "@/components/ChartCard";
import StatsTable, { formatNumber as fmt, type StatsRow } from "@/components/StatsTable";
import IntervalPlot, { type Interval } from "@/components/IntervalPlot";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { histogram, niceCeil, niceTicks } from "@/lib/multivariate";
import { calculateKurtosis, calculateSkewness } from "@/lib/statistics";
import { studentTQuantile } from "@/lib/special";
import { populations, findPopulation, defaultParams, hasFiniteVariance, type Params } from "@/lib/populations1d";
import {
  computeStatistic,
  findStatistic,
  integerBins,
  latticeBins,
  normalQQ,
  pilotDomain,
  robustCenterScale,
  sampleMean,
  sampleSd,
  statisticOptions,
  statisticTheory,
  type BinLayout,
  type StatisticKey,
} from "@/lib/clt1d";

const initialPopulation = "exponential";
const initialSampleSize = 30;
const initialNumSamples = 1000;
const initialAnimationSpeed = 50;
const populationDrawSize = 20000;
const histogramBins = 40;
const Y_TICK_COUNT = 4;
const QQ_X_LIMIT = 3.5;
const Z_95 = 1.959964;
const CI_ROWS = 50;

const COLORS = {
  population: "#94a3b8",
  populationMean: "#334155",
  currentSample: "#f97316",
  means: "#818cf8",
  normalCurve: "#dc2626",
  covers: "#6366f1",
  misses: "#dc2626",
};

type CiMethod = "t" | "zs" | "zsigma";

const ciMethods: { value: CiMethod; label: string; formula: string; explanation: string }[] = [
  {
    value: "t",
    label: "t interval",
    formula: "x̄ ± t* · s/√n",
    explanation: "The textbook interval when σ is unknown: it uses the sample SD s and the wider t critical value t* with n − 1 degrees of freedom.",
  },
  {
    value: "zs",
    label: "z with s",
    formula: "x̄ ± 1.96 · s/√n",
    explanation: "A common shortcut: s in place of σ but keeping 1.96. Too narrow for small n, so it covers less than 95%.",
  },
  {
    value: "zsigma",
    label: "z with known σ",
    formula: "x̄ ± 1.96 · σ/√n",
    explanation: "Uses the true σ, which you rarely know in practice. Its coverage depends only on how normal the sample mean is.",
  },
];

const populationOptions = populations.map((p) => ({ value: p.value, label: p.label, group: p.group }));

// Slider 1..100 → roughly 1.6 to 1300 samples per second
const samplesPerSecond = (speed: number) => 1.5 * Math.pow(1.07, speed);

interface SampleSummary {
  mean: number;
  sd: number;
}

const Index = () => {
  const [populationValue, setPopulationValue] = useState(initialPopulation);
  const [params, setParams] = useState<Params>(() => defaultParams(findPopulation(initialPopulation)));
  const [statisticKey, setStatisticKey] = useState<StatisticKey>("mean");
  const [ciMethod, setCiMethod] = useState<CiMethod>("t");
  const [currentSampleSize, setCurrentSampleSize] = useState(initialSampleSize);
  const [currentNumSamples, setCurrentNumSamples] = useState(initialNumSamples);
  const [animationSpeed, setAnimationSpeed] = useState(initialAnimationSpeed);
  const [isRunning, setIsRunning] = useState(false);
  // Sample data lives in refs (mutated in place); `count` triggers re-renders
  const [count, setCount] = useState(0);
  const [, forceRender] = useReducer((x: number) => x + 1, 0);
  const samplesRef = useRef<number[][]>([]);
  const summariesRef = useRef<SampleSummary[]>([]); // mean and SD of each sample, for the intervals
  const statsRef = useRef<number[]>([]); // the selected statistic of each sample

  const population = findPopulation(populationValue);
  const statistic = findStatistic(statisticKey);
  const moments = useMemo(() => population.moments(params), [population, params]);
  const finite = hasFiniteVariance(moments);
  const n = currentSampleSize;
  const theory = useMemo(() => statisticTheory(statisticKey, population, params, n), [statisticKey, population, params, n]);

  const resetSimulation = useCallback(() => {
    setIsRunning(false);
    samplesRef.current = [];
    summariesRef.current = [];
    statsRef.current = [];
    setCount(0);
  }, []);

  // Samples from a different population or n belong to a different sampling distribution, so
  // these handlers reset. Resetting here rather than in an effect stops the run in the same
  // render; from an effect, the animation loop would restart once and draw a stray sample.
  const changeSampleSize = (value: number) => {
    resetSimulation();
    setCurrentSampleSize(value);
  };

  const changePopulation = (value: string) => {
    resetSimulation();
    setPopulationValue(value);
    setParams(defaultParams(findPopulation(value)));
  };

  const changeParam = (key: string, value: number) => {
    resetSimulation();
    setParams((prev) => {
      const next = { ...prev, [key]: value };
      return population.constrain ? population.constrain(next, key) : next;
    });
  };

  const changeStatistic = (value: string) => {
    const next = findStatistic(value);
    setStatisticKey(next.value);
    if (currentSampleSize < next.minSampleSize) changeSampleSize(next.minSampleSize);
  };

  // The same samples can be summarized by any statistic, so switching recomputes rather than resets
  useEffect(() => {
    statsRef.current = samplesRef.current.map((s) => computeStatistic(statisticKey, s));
    forceRender();
  }, [statisticKey]);

  // A large draw from the population, shown as its histogram
  const populationHistogram = useMemo(() => {
    const [min, max] = population.domain(params);
    const layout: BinLayout = population.discrete
      ? integerBins(min, max)
      : { lo: min, hi: max, bins: histogramBins };
    const draws = Array.from({ length: populationDrawSize }, () => population.sample(params));
    return { layout, bins: histogram(draws, layout.lo, layout.hi, layout.bins, null) };
  }, [population, params]);
  const populationDomain: [number, number] = [populationHistogram.layout.lo, populationHistogram.layout.hi];
  const populationYMax = niceCeil(
    Math.max(...populationHistogram.bins.map((b) => b.density)) * 1.05,
    Y_TICK_COUNT
  );

  // Axis for the statistic: ±4 SD around a normal prediction, otherwise from a quick pilot simulation
  const drawSample = useCallback(
    () => Array.from({ length: n }, () => population.sample(params)),
    [population, params, n]
  );
  const statRange = useMemo<[number, number]>(
    () =>
      theory.kind === "normal"
        ? [theory.center - 4 * theory.sd, theory.center + 4 * theory.sd]
        : pilotDomain(() => computeStatistic(statisticKey, drawSample())),
    [theory, statisticKey, drawSample]
  );
  const statLayout: BinLayout = population.discrete
    ? latticeBins(statRange[0], statRange[1], theory.latticeDenom, histogramBins)
    : { lo: statRange[0], hi: statRange[1], bins: histogramBins };
  const statDomain: [number, number] = [statLayout.lo, statLayout.hi];
  // Height of the theory curve, found on a fine grid so the y-axis doesn't jump while bars fill in
  const theoryPeak = useMemo(() => {
    if (!theory.density) return 0;
    let peak = 0;
    for (let i = 0; i <= 400; i++) {
      const v = theory.density(statDomain[0] + ((statDomain[1] - statDomain[0]) * i) / 400);
      if (Number.isFinite(v)) peak = Math.max(peak, v);
    }
    return peak;
  }, [theory, statDomain[0], statDomain[1]]); // eslint-disable-line react-hooks/exhaustive-deps

  // Axis for the confidence intervals: around μ, wide enough for the t interval at small n
  const tStar = useMemo(() => (n >= 2 ? studentTQuantile(0.975, n - 1) : NaN), [n]);
  const meanFinite = Number.isFinite(moments.mean);
  const ciDomain = useMemo<[number, number]>(() => {
    if (!meanFinite) return [0, 1];
    if (finite) {
      const half = 4 * Math.sqrt(moments.variance / n) * Math.max(1, (tStar || Z_95) / Z_95);
      return [moments.mean - half, moments.mean + half];
    }
    // Infinite variance: no σ/√n scale, so take the spread of simulated means
    const [lo, hi] = pilotDomain(() => sampleMean(drawSample()));
    const half = Math.max(moments.mean - lo, hi - moments.mean);
    return [moments.mean - half, moments.mean + half];
  }, [meanFinite, finite, moments, n, tStar, drawSample]);

  const drawOneSample = useCallback(() => {
    const sample = drawSample();
    samplesRef.current.push(sample);
    summariesRef.current.push({ mean: sampleMean(sample), sd: sampleSd(sample) });
    statsRef.current.push(computeStatistic(statisticKey, sample));
  }, [drawSample, statisticKey]);

  useEffect(() => {
    if (!isRunning) return;
    let frame: number;
    let last = performance.now();
    let pending = 1; // draw the first sample immediately
    const rate = samplesPerSecond(animationSpeed);

    const tick = (now: number) => {
      pending += ((now - last) / 1000) * rate;
      last = now;
      const k = Math.min(Math.floor(pending), currentNumSamples - samplesRef.current.length);
      pending -= Math.floor(pending);
      for (let i = 0; i < k; i++) drawOneSample();
      if (k > 0) setCount(samplesRef.current.length);

      if (samplesRef.current.length >= currentNumSamples) {
        setIsRunning(false);
        toast.success(`Completed ${currentNumSamples} samples of size ${currentSampleSize}`);
        return;
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [isRunning, animationSpeed, currentNumSamples, currentSampleSize, drawOneSample]);

  const toggleSimulation = () => {
    // Play after a finished run starts a fresh one
    if (!isRunning && samplesRef.current.length >= currentNumSamples) {
      samplesRef.current = [];
      summariesRef.current = [];
      statsRef.current = [];
      setCount(0);
    }
    setIsRunning((prev) => !prev);
  };

  const stepOnce = () => {
    setIsRunning(false);
    if (samplesRef.current.length >= currentNumSamples) return;
    drawOneSample();
    setCount(samplesRef.current.length);
  };

  const downloadData = () => {
    const paramText = Object.entries(params).map(([k, v]) => `${k}=${v}`).join(" ");
    const header = statisticKey === "mean" ? "Sample,Values,Mean,SD" : `Sample,Values,Mean,SD,${statistic.label}`;
    const rows = samplesRef.current.map((sample, i) => {
      const { mean, sd } = summariesRef.current[i];
      const cells = [i + 1, `"${sample.join(" ")}"`, mean, sd];
      if (statisticKey !== "mean") cells.push(statsRef.current[i]);
      return cells.join(",");
    });
    const csv = [`# ${population.label} (${paramText}), n=${n}`, header, ...rows].join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `clt_${population.value}_n${n}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const values = statsRef.current;
  const currentSample = samplesRef.current[samplesRef.current.length - 1] ?? [];
  const currentValue = values[values.length - 1];
  const statHistogram = histogram(values, statLayout.lo, statLayout.hi, statLayout.bins, theory.density);
  const statYMax = niceCeil(
    Math.max(theoryPeak * 1.15, ...statHistogram.map((b) => b.density), 1e-9),
    Y_TICK_COUNT
  );
  // The variance is in squared units, so it has no place on the population's axis
  const showValueOnPopulation = statisticKey !== "variance" && currentValue !== undefined;

  // Q–Q plot: standardize with the predicted center and SD, or robustly when there is no prediction
  const normalPrediction = theory.kind === "normal";
  const qqScale = normalPrediction ? { center: theory.center, scale: theory.sd } : robustCenterScale(values);
  const qqPoints = normalQQ(values, qqScale.center, qqScale.scale);
  const qqYLimit = Math.min(
    12,
    Math.max(QQ_X_LIMIT, Math.ceil(Math.max(0, ...qqPoints.map((p) => Math.abs(p.y)))))
  );

  // Observed vs. predicted summary of the statistic
  const observedMean = values.length ? sampleMean(values) : null;
  const observedSd = values.length > 1 ? sampleSd(values) : null;
  const within95 =
    normalPrediction && values.length
      ? values.filter((v) => Math.abs(v - theory.center) <= Z_95 * theory.sd).length / values.length
      : null;
  const isMean = statisticKey === "mean";
  const statsRows: StatsRow[] = [
    {
      label: isMean ? "Mean of the sample means (μ)" : `Mean of the sample ${statistic.plural}`,
      theory: isMean ? moments.mean : theory.center,
      observed: observedMean,
    },
    {
      label: isMean ? "SD of the sample means (σ / √n)" : `SD of the sample ${statistic.plural}`,
      // For the mean: ∞ for an infinite variance, — when it doesn't exist (Cauchy)
      theory: isMean ? Math.sqrt(moments.variance / n) : theory.sd,
      observed: observedSd,
    },
    ...(normalPrediction
      ? [{ label: isMean ? "Share within μ ± 1.96 σ/√n" : "Share within ±1.96 SD of the prediction", theory: 0.95, observed: within95 }]
      : []),
    {
      label: isMean ? "Skewness of the sample means (γ₁ / √n; normal: 0)" : `Skewness of the sample ${statistic.plural} (normal: 0)`,
      theory: isMean ? moments.skewness / Math.sqrt(n) : normalPrediction ? 0 : NaN,
      observed: values.length >= 3 ? calculateSkewness(values) : null,
    },
    {
      label: isMean ? "Excess kurtosis of the sample means (γ₂ / n; normal: 0)" : `Excess kurtosis of the sample ${statistic.plural} (normal: 0)`,
      theory: isMean ? moments.exKurtosis / n : normalPrediction ? 0 : NaN,
      observed: values.length >= 4 ? calculateKurtosis(values) : null,
    },
  ];

  // Confidence intervals for μ from each sample, by all three methods
  const sigma = Math.sqrt(moments.variance);
  const ciAvailable = meanFinite && n >= 2;
  const halfWidth = (s: SampleSummary, method: CiMethod) =>
    method === "t" ? (tStar * s.sd) / Math.sqrt(n) : method === "zs" ? (Z_95 * s.sd) / Math.sqrt(n) : (Z_95 * sigma) / Math.sqrt(n);
  const coverage = (method: CiMethod) => {
    if (!ciAvailable || (method === "zsigma" && !finite)) return null;
    const summaries = summariesRef.current;
    if (!summaries.length) return null;
    let hits = 0;
    for (const s of summaries) if (Math.abs(s.mean - moments.mean) <= halfWidth(s, method)) hits++;
    return hits / summaries.length;
  };
  const activeCiMethod: CiMethod = ciMethod === "zsigma" && !finite ? "t" : ciMethod;
  const recentIntervals: Interval[] = ciAvailable
    ? summariesRef.current.slice(-CI_ROWS).map((s) => {
        const h = halfWidth(s, activeCiMethod);
        return { lo: s.mean - h, hi: s.mean + h, center: s.mean, covers: Math.abs(s.mean - moments.mean) <= h };
      })
    : [];
  const ciRows: StatsRow[] = ciMethods
    .filter((m) => m.value !== "zsigma" || finite)
    .map((m) => ({ label: `${m.label}: ${m.formula}`, theory: 0.95, observed: coverage(m.value) }));
  const ciUnavailableReason = !meanFinite
    ? `The ${population.label.split(" (")[0]} population has no finite mean μ, so there is nothing for an interval to cover.`
    : n < 2
      ? "Intervals need the sample SD, so set n to at least 2."
      : null;

  const statDescription = isMean && normalPrediction
    ? `The x-axis zooms with n, so the predicted curve N(${fmt(theory.center, 3)}, ${fmt(theory.sd, 3)}²) stays the same size on screen.`
    : theory.explanation;
  const predictionHeader = isMean ? "CLT prediction" : normalPrediction ? "Large-n prediction" : "Prediction";

  return (
    <AppShell
      title="Central Limit Theorem"
      subtitle="Draw repeated samples from a population and average each one. Whatever the population's shape, as long as its variance is finite, the sample means pile up into a normal curve."
    >
      <SimulationControls
        distributions={populationOptions}
        distribution={populationValue}
        distributionDescription={population.description(params)}
        onDistributionChange={changePopulation}
        sampleSize={currentSampleSize}
        onSampleSizeChange={changeSampleSize}
        minSampleSize={statistic.minSampleSize}
        statisticNoun={statistic.noun}
        numSamples={currentNumSamples}
        onNumSamplesChange={setCurrentNumSamples}
        speed={animationSpeed}
        onSpeedChange={setAnimationSpeed}
        samplesPerSecond={samplesPerSecond(animationSpeed)}
        count={count}
        isRunning={isRunning}
        onToggle={toggleSimulation}
        onStep={stepOnce}
        onReset={resetSimulation}
        onDownload={downloadData}
        extra={
          <div className="space-y-5">
            <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-4">
              <div>
                <Label htmlFor="statistic">Statistic of each sample</Label>
                <Select value={statisticKey} onValueChange={changeStatistic}>
                  <SelectTrigger id="statistic" className="mt-2 w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {statisticOptions.map((s) => (
                      <SelectItem key={s.value} value={s.value}>
                        {s.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <p className="mt-2 text-sm text-muted-foreground">
                  {isMean ? "The CLT is about means. Try others to see which also turn normal." : "Switching keeps the samples already drawn."}
                </p>
              </div>
              {population.params.map((spec) => (
                <SliderField
                  key={`${population.value}-${spec.key}`}
                  id={`param-${spec.key}`}
                  label={spec.label}
                  display={fmt(params[spec.key], 3)}
                  value={params[spec.key]}
                  min={spec.min}
                  max={spec.max}
                  step={spec.step}
                  onChange={(v) => changeParam(spec.key, v)}
                />
              ))}
            </div>
            <p className="text-sm text-muted-foreground tabular-nums">
              <span className="font-medium text-foreground">Population moments: </span>
              μ = {fmt(moments.mean, 3)}, σ = {fmt(sigma, 3)}, skewness γ₁ = {fmt(moments.skewness, 3)}, excess kurtosis γ₂ ={" "}
              {fmt(moments.exKurtosis, 3)}
            </p>
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Population"
          description={`Each sample is drawn from this population and summarized by its ${statistic.noun}.`}
          legend={[
            { label: "Population shape", color: COLORS.population, kind: "bar" },
            ...(meanFinite ? [{ label: "Population mean μ", color: COLORS.populationMean, kind: "dashed" as const }] : []),
            { label: `Current sample (${currentSampleSize} values)`, color: COLORS.currentSample, kind: "dot" },
            ...(statisticKey !== "variance" ? [{ label: `Its ${statistic.noun}`, color: COLORS.currentSample, kind: "line" as const }] : []),
          ]}
        >
          <ResponsiveContainer width="100%" height={320}>
            <ComposedChart data={populationHistogram.bins} barCategoryGap={1} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="x"
                type="number"
                domain={populationDomain}
                ticks={niceTicks(populationDomain[0], populationDomain[1])}
                tickFormatter={(v) => fmt(v, 3)}
                label={{ value: "Value", position: "insideBottom", offset: -4 }}
                height={44}
              />
              <YAxis
                domain={[0, populationYMax]}
                ticks={niceTicks(0, populationYMax, Y_TICK_COUNT)}
                tickFormatter={(v) => fmt(v, 3)}
                width={52}
                label={{ value: "Density", angle: -90, position: "insideLeft", offset: 10 }}
              />
              <Bar dataKey="density" fill={COLORS.population} isAnimationActive={false} />
              {meanFinite && (
                <ReferenceLine x={moments.mean} stroke={COLORS.populationMean} strokeDasharray="5 4" strokeWidth={1.5} />
              )}
              {/* Reference dots rather than a Scatter series, whose x-values would shrink the bar widths */}
              {currentSample.map((v, i) => (
                <ReferenceDot key={i} x={v} y={0} r={4} fill={COLORS.currentSample} stroke="white" ifOverflow="discard" />
              ))}
              {showValueOnPopulation && (
                <ReferenceLine x={currentValue} stroke={COLORS.currentSample} strokeWidth={2} ifOverflow="discard" />
              )}
            </ComposedChart>
          </ResponsiveContainer>
        </ChartCard>

        <ChartCard
          title={`Distribution of sample ${statistic.plural}`}
          description={statDescription}
          legend={[
            { label: `Sample ${statistic.plural} so far`, color: COLORS.means, kind: "bar" },
            ...(theory.density
              ? [{
                  label: isMean && normalPrediction ? "CLT prediction" : normalPrediction ? "Large-n normal prediction" : "Exact distribution",
                  color: COLORS.normalCurve,
                  kind: "line" as const,
                }]
              : []),
            { label: `Latest ${statistic.noun}`, color: COLORS.currentSample, kind: "line" },
          ]}
          empty={count === 0}
        >
          <ResponsiveContainer width="100%" height={320}>
            <ComposedChart data={statHistogram} barCategoryGap={1} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="x"
                type="number"
                domain={statDomain}
                ticks={niceTicks(statDomain[0], statDomain[1])}
                tickFormatter={(v) => fmt(v, 3)}
                label={{ value: `Sample ${statistic.noun}`, position: "insideBottom", offset: -4 }}
                height={44}
              />
              <YAxis
                domain={[0, statYMax]}
                ticks={niceTicks(0, statYMax, Y_TICK_COUNT)}
                tickFormatter={(v) => fmt(v, 3)}
                width={52}
                label={{ value: "Density", angle: -90, position: "insideLeft", offset: 10 }}
              />
              <Bar dataKey="density" fill={COLORS.means} isAnimationActive={false} />
              {theory.density && (
                <Line dataKey="theory" stroke={COLORS.normalCurve} strokeWidth={2} dot={false} isAnimationActive={false} />
              )}
              {currentValue !== undefined && (
                <ReferenceLine x={currentValue} stroke={COLORS.currentSample} strokeWidth={2} ifOverflow="discard" />
              )}
            </ComposedChart>
          </ResponsiveContainer>
        </ChartCard>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title={`Normal Q–Q plot of the sample ${statistic.plural}`}
          description={
            normalPrediction
              ? `Each point compares a quantile of the standardized ${statistic.plural} (centered and scaled by the prediction) with the same quantile of a standard normal. If they are normal the points lie on the diagonal; a bend means skew, and S-shaped tails mean heavier or lighter tails than normal.`
              : `No normal prediction to standardize by, so the ${statistic.plural} are centered at their median and scaled by IQR / 1.349. A bend means skew; points peeling off at the ends mean tails heavier than a normal's.`
          }
          legend={[
            { label: `Sample-${statistic.noun} quantiles`, color: COLORS.means, kind: "dot" },
            { label: "Perfectly normal", color: COLORS.normalCurve, kind: "line" },
          ]}
          empty={count === 0}
        >
          <ResponsiveContainer width="100%" height={320}>
            <ScatterChart margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                dataKey="x"
                type="number"
                domain={[-QQ_X_LIMIT, QQ_X_LIMIT]}
                ticks={niceTicks(-QQ_X_LIMIT, QQ_X_LIMIT)}
                allowDataOverflow
                label={{ value: "Standard normal quantile", position: "insideBottom", offset: -4 }}
                height={44}
              />
              <YAxis
                dataKey="y"
                type="number"
                domain={[-qqYLimit, qqYLimit]}
                ticks={niceTicks(-qqYLimit, qqYLimit)}
                allowDataOverflow
                width={52}
                label={{ value: "Standardized", angle: -90, position: "insideLeft", offset: 10 }}
              />
              <ReferenceLine
                segment={[
                  { x: -QQ_X_LIMIT, y: -QQ_X_LIMIT },
                  { x: QQ_X_LIMIT, y: QQ_X_LIMIT },
                ]}
                stroke={COLORS.normalCurve}
                strokeWidth={2}
                ifOverflow="hidden"
              />
              <Scatter data={qqPoints} fill={COLORS.means} isAnimationActive={false} shape={QQDot} />
            </ScatterChart>
          </ResponsiveContainer>
        </ChartCard>

        <StatsTable rows={statsRows} predictionHeader={predictionHeader} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="95% confidence intervals for μ"
          description={`Each bar is the interval ${ciMethods.find((m) => m.value === activeCiMethod)!.formula} from one sample; the ${CI_ROWS} most recent are shown, newest at the top. Red bars miss the true μ (dashed line). About 1 in 20 should miss.`}
          legend={[
            { label: "Covers μ", color: COLORS.covers, kind: "line" },
            { label: "Misses μ", color: COLORS.misses, kind: "line" },
            { label: "True μ", color: COLORS.populationMean, kind: "dashed" },
          ]}
          empty={count === 0 && !ciUnavailableReason}
        >
          <div className="space-y-4">
            <ToggleGroup
              type="single"
              variant="outline"
              size="sm"
              value={activeCiMethod}
              onValueChange={(v) => v && setCiMethod(v as CiMethod)}
              className="justify-start"
            >
              {ciMethods.map((m) => (
                <ToggleGroupItem key={m.value} value={m.value} disabled={m.value === "zsigma" && !finite}>
                  {m.label}
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
            <p className="text-sm text-muted-foreground">{ciMethods.find((m) => m.value === activeCiMethod)!.explanation}</p>
            {ciUnavailableReason ? (
              <p className="rounded-md bg-slate-50 p-4 text-sm text-slate-600 ring-1 ring-slate-200">{ciUnavailableReason}</p>
            ) : (
              <IntervalPlot
                intervals={recentIntervals}
                truth={moments.mean}
                domain={ciDomain}
                coverColor={COLORS.covers}
                missColor={COLORS.misses}
                truthColor={COLORS.populationMean}
                rows={CI_ROWS}
              />
            )}
          </div>
        </ChartCard>

        <div className="space-y-6">
          <StatsTable
            title="Coverage: share of intervals that contain μ"
            predictionHeader="Nominal"
            rows={ciAvailable ? ciRows : []}
          />
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-lg">Things to try</CardTitle>
            </CardHeader>
            <CardContent>
              <ul className="list-disc space-y-1.5 pl-5 text-sm text-muted-foreground">
                <li>Set n to 3 and compare the t interval with "z with s": the shortcut covers well under 95%.</li>
                <li>With a skewed population (Exponential, Log-normal) and small n, even the t interval falls short, and the misses fall mostly on one side.</li>
                <li>Pareto with α = 1.5 has a mean but no variance: coverage stays below 95% even at n = 100.</li>
                <li>Switch the statistic to the maximum: unlike the mean, it never becomes normal.</li>
                <li>For Cauchy the mean never settles, but the median is normal for large n.</li>
              </ul>
            </CardContent>
          </Card>
        </div>
      </div>
    </AppShell>
  );
};

// Small dots: the default Scatter symbol is too large for 200 points
const QQDot = (props: { cx?: number; cy?: number; fill?: string }) =>
  props.cx === undefined || props.cy === undefined ? null : (
    <circle cx={props.cx} cy={props.cy} r={2.5} fill={props.fill} fillOpacity={0.8} />
  );

export default Index;
