import { useState, useMemo } from "react";
import { ReferenceLine } from "recharts";
import AppShell from "@/components/AppShell";
import SimulationControls from "@/components/SimulationControls";
import ChartCard from "@/components/ChartCard";
import StatsTable, { formatNumber as fmt } from "@/components/StatsTable";
import DensityHistogram from "@/components/DensityHistogram";
import { Slider } from "@/components/ui/slider";
import { Label } from "@/components/ui/label";
import ScatterCanvas from "@/components/ScatterCanvas";
import ScatterCanvas3D, { initialRotation } from "@/components/ScatterCanvas3D";
import CopulaBuilder from "@/components/CopulaBuilder";
import { useMeansSimulation, samplesPerSecond, downloadMeansCsv } from "@/hooks/use-means-simulation";
import {
  vecMean,
  vecCov,
  scaleMatrix,
  cholesky,
  mahalanobisSq,
  chiSqQuantile,
  chiSqPdf,
  ellipsoidWireframe,
  ellipsePoints,
  histogram,
  normalPdf,
  dot,
  quadForm,
  type Matrix,
  type ParentDistribution,
} from "@/lib/multivariate";
import { parentDistributions3D } from "@/lib/populations3d";
import { buildCopulaPopulation, type CopulaSpec } from "@/lib/copula";

const D = 3;
const AXES = [0, 1, 2];
const PAIRS: [number, number][] = [[0, 1], [0, 2], [1, 2]];
const SUB = ["₁", "₂", "₃"];

const initialSampleSize = 10;
const initialNumSamples = 1000;
const initialAnimationSpeed = 50;
const populationCloudSize = 3000;
const ellipseLevel = 0.95;
const histogramBins = 30;
const initialAzimuth = 30;
const initialElevation = 30;
// χ²₃ histogram range; P(χ²₃ > 14) ≈ 0.3%
const chiSqMax = 14;
const COPULA_VALUE = "copula";
const populationOptions = [...parentDistributions3D, { value: COPULA_VALUE, label: "Build your own (copula)" }];
const initialCopulaSpec: CopulaSpec = { marginals: ["exponential", "uniform", "u-shaped"], family: "clayton", tau: 0.6 };

const COLORS = {
  population: "rgba(100, 116, 139, 0.25)",
  currentSample: "#f97316",
  means: "rgba(79, 70, 229, 0.45)",
  latestMean: "#f97316",
  ellipse: "#dc2626",
  ellipsoid: "rgba(220, 38, 38, 0.45)",
  meanBars: "#818cf8",
  direction: "#0f766e",
};

const sub = (m: Matrix, [i, j]: [number, number]): Matrix => [
  [m[i][i], m[i][j]],
  [m[j][i], m[j][j]],
];
const corr = (c: Matrix, i: number, j: number) => c[i][j] / Math.sqrt(c[i][i] * c[j][j]);

const Multivariate3D = () => {
  const [distributionValue, setDistributionValue] = useState(parentDistributions3D[0].value);
  const [sampleSize, setSampleSize] = useState(initialSampleSize);
  const [numSamples, setNumSamples] = useState(initialNumSamples);
  const [animationSpeed, setAnimationSpeed] = useState(initialAnimationSpeed);
  const [azimuth, setAzimuth] = useState(initialAzimuth);
  const [elevation, setElevation] = useState(initialElevation);
  const [copulaSpec, setCopulaSpec] = useState(initialCopulaSpec);
  // One view angle shared by both 3D plots, so they're always seen from the same side
  const [rotation, setRotation] = useState(initialRotation);

  const isCopula = distributionValue === COPULA_VALUE;
  // Built only while selected: it may run a large pilot simulation to estimate Σ
  const copulaPopulation = useMemo(() => (isCopula ? buildCopulaPopulation(copulaSpec) : null), [isCopula, copulaSpec]);
  const parent: ParentDistribution =
    copulaPopulation ?? parentDistributions3D.find((d) => d.value === distributionValue) ?? parentDistributions3D[0];

  // For copula populations, keep the percentiles too, for the copula plot
  const { populationCloud, uniformCloud } = useMemo(() => {
    if (copulaPopulation) {
      const u = Array.from({ length: populationCloudSize }, copulaPopulation.sampleUniforms);
      return { populationCloud: u.map(copulaPopulation.toPoint), uniformCloud: u };
    }
    return { populationCloud: Array.from({ length: populationCloudSize }, () => parent.sample()), uniformCloud: [] };
  }, [parent, copulaPopulation]);

  // The CLT needs finite variance. A coordinate without it (Cauchy) gets no normal prediction,
  // and the joint predictions (ellipsoid, projection, distance) need all three coordinates.
  const finiteVar = AXES.map((i) => Number.isFinite(parent.cov[i][i]));
  const hasJointTheory = finiteVar.every(Boolean);

  // CLT limit: sample mean ≈ N(μ, Σ/n)
  const theoryCov = useMemo(() => scaleMatrix(parent.cov, 1 / sampleSize), [parent, sampleSize]);
  const theoryChol = useMemo(() => (hasJointTheory ? cholesky(theoryCov) : null), [hasJointTheory, theoryCov]);
  const theorySd = AXES.map((i) => Math.sqrt(theoryCov[i][i]));
  const r2 = chiSqQuantile(ellipseLevel, D);
  const pairR2 = chiSqQuantile(ellipseLevel, 2);
  const ellipsoid = useMemo(
    () => (hasJointTheory ? ellipsoidWireframe(parent.mean, theoryCov, r2) : []),
    [hasJointTheory, parent, theoryCov, r2]
  );

  // Zoom the means plots so their shape stays visible as they shrink with n. A coordinate the
  // CLT doesn't cover keeps the population's window: its means don't shrink.
  const meansDomain = AXES.map((i) =>
    finiteVar[i] ? [parent.mean[i] - 4 * theorySd[i], parent.mean[i] + 4 * theorySd[i]] : parent.domain[i]
  ) as [number, number][];
  const center = meansDomain.map(([lo, hi]) => (lo + hi) / 2);
  const halfWidth = meansDomain.map(([lo, hi]) => (hi - lo) / 2);
  // Copula populations mix very different scales, so let each axis use its own
  const equalAspect = !isCopula;

  const { count, isRunning, means, lastSample, toggle, step, reset } = useMeansSimulation(
    parent,
    sampleSize,
    numSamples,
    animationSpeed
  );

  const downloadData = () =>
    downloadMeansCsv(means, ["mean_x1", "mean_x2", "mean_x3"], `clt3d_${parent.value}_n${sampleSize}.csv`);

  const latestMean = means.length ? [means[means.length - 1]] : [];

  // Observed vs. theoretical summary of the sample means
  const observedMean = means.length ? vecMean(means) : null;
  const observedCov = means.length > 1 ? vecCov(means) : null;

  // Squared Mahalanobis distance of each mean from μ: ≈ χ² with 3 degrees of freedom
  const distances = theoryChol ? means.map((m) => mahalanobisSq(m, parent.mean, theoryChol)) : [];
  const fractionInside = distances.length ? distances.filter((v) => v <= r2).length / distances.length : null;
  const chiSq = histogram(distances, 0, chiSqMax, histogramBins, (x) => chiSqPdf(x, D));

  // Projection onto the unit direction a with the given azimuth and elevation: by the CLT, aᵀX̄ ≈ N(aᵀμ, aᵀΣa / n)
  const az = (azimuth * Math.PI) / 180;
  const el = (elevation * Math.PI) / 180;
  const direction = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
  const projMean = dot(direction, center);
  const projSd = hasJointTheory ? Math.sqrt(quadForm(direction, theoryCov)) : NaN;
  const projHalfWidth = hasJointTheory
    ? 4 * projSd
    : AXES.reduce((sum, i) => sum + Math.abs(direction[i]) * halfWidth[i], 0);
  const projDomain: [number, number] = [projMean - projHalfWidth, projMean + projHalfWidth];
  const projection = histogram(
    means.map((m) => dot(direction, m)),
    projDomain[0],
    projDomain[1],
    histogramBins,
    hasJointTheory ? (x) => normalPdf(x, projMean, projSd) : null
  );
  const projObservedSd = means.length > 1 ? Math.sqrt(quadForm(direction, vecCov(means))) : null;
  // Run the direction line through the centre until it meets the box
  const reach = Math.min(...AXES.map((i) => (Math.abs(direction[i]) > 1e-9 ? halfWidth[i] / Math.abs(direction[i]) : Infinity)));
  const directionLine = [-1, 1].map((s) => center.map((c, i) => c + s * reach * direction[i]));

  const statsRows = [
    ...AXES.map((i) => ({ label: `Mean of X̄${SUB[i]}`, theory: parent.mean[i], observed: observedMean?.[i] })),
    ...AXES.map((i) => ({
      label: `Var(X̄${SUB[i]})  = Σ${SUB[i]}${SUB[i]} / n`,
      theory: theoryCov[i][i],
      observed: observedCov?.[i][i],
    })),
    ...PAIRS.map(([i, j]) => ({
      label: `Corr(X̄${SUB[i]}, X̄${SUB[j]})`,
      theory: corr(parent.cov, i, j),
      observed: observedCov ? corr(observedCov, i, j) : null,
    })),
    { label: `SD along the chosen direction  = √(aᵀΣa / n)`, theory: projSd, observed: projObservedSd },
    {
      label: `Share inside the ${ellipseLevel * 100}% ellipsoid`,
      theory: hasJointTheory ? ellipseLevel : NaN,
      observed: fractionInside,
    },
  ];

  const copulaNote = copulaPopulation?.covEstimated
    ? " This population has no formula for its covariances, so the prediction uses values estimated from 200,000 simulated points."
    : "";
  const axisLabels = AXES.map((i) => `X${SUB[i]}`);
  const meanLabels = AXES.map((i) => `X̄${SUB[i]}`);

  return (
    <AppShell
      title="Multivariate Central Limit Theorem (3D)"
      subtitle="Now with three numbers per data point. Whatever the population's shape, the mean vectors form a 3D bell-shaped cloud centred at μ with covariance Σ/n."
    >
      <details className="group rounded-lg border bg-white px-5 py-3 text-sm text-slate-700 shadow-sm">
        <summary className="cursor-pointer select-none font-medium text-slate-900">What am I looking at?</summary>
        <div className="mt-3 space-y-3 max-w-3xl">
          <p>
            <strong>Same idea as the 2D page, with one more number per point.</strong> Each data point is (X₁, X₂, X₃),
            like height, weight and age. Each sample grabs n random points and averages them into one point. Repeat that
            many times.
          </p>
          <p>
            <strong>The result:</strong> the averages form a rugby-ball-shaped blob, the 3D version of a bell curve. That
            holds even when the population is a cube, a hollow sphere or two separate clumps.
          </p>
          <p>
            <strong>The red mesh</strong> is the CLT&apos;s prediction of the region where 95% of the averages will land.
            Drag either 3D plot to turn it around.
          </p>
          <p>
            <strong>The charts further down</strong> check the cloud without needing 3D: look at it flat from three
            sides, squash it onto any single direction, or measure how far each average is from the centre. That last
            check works the same way in 4, 10 or 100 dimensions.
          </p>
        </div>
      </details>

      <SimulationControls
        distributions={populationOptions}
        distribution={distributionValue}
        distributionDescription={parent.description}
        onDistributionChange={setDistributionValue}
        sampleSize={sampleSize}
        onSampleSizeChange={setSampleSize}
        numSamples={numSamples}
        onNumSamplesChange={setNumSamples}
        speed={animationSpeed}
        onSpeedChange={setAnimationSpeed}
        samplesPerSecond={samplesPerSecond(animationSpeed)}
        count={count}
        isRunning={isRunning}
        onToggle={toggle}
        onStep={step}
        onReset={reset}
        onDownload={downloadData}
      />

      {isCopula && <CopulaBuilder spec={copulaSpec} onChange={setCopulaSpec} uniformCloud={uniformCloud} />}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Population"
          description="Every grey dot is one possible data point. Each sample picks some of these at random and averages them into one point on the right."
          legend={[
            { label: "Population", color: "#94a3b8", kind: "dot" },
            { label: `Current sample (${sampleSize} points)`, color: COLORS.currentSample, kind: "dot" },
          ]}
        >
          <ScatterCanvas3D
            layers={[
              { points: populationCloud, color: COLORS.population, radius: 1.6 },
              { points: lastSample, color: COLORS.currentSample, radius: 3.5 },
            ]}
            domains={parent.domain}
            labels={axisLabels}
            rotation={rotation}
            onRotate={setRotation}
            equalAspect={equalAspect}
          />
        </ChartCard>

        <ChartCard
          title="Sample means (X̄₁, X̄₂, X̄₃)"
          description={
            hasJointTheory
              ? `One point per sample: the average of its points. The CLT predicts 95% of these land inside the red ellipsoid, worked out from just the population's centre and covariance. The axes zoom with n.${copulaNote}`
              : "One point per sample: the average of its points. There's no red ellipsoid: a Cauchy coordinate has no mean or variance, so the CLT makes no prediction. Its averages stay just as spread out as single draws, for every n."
          }
          legend={[
            { label: "Sample means", color: "#4f46e5", kind: "dot" },
            { label: "Latest mean", color: COLORS.latestMean, kind: "dot" },
            ...(hasJointTheory
              ? [{ label: "CLT prediction: 95% ellipsoid of N(μ, Σ/n)", color: COLORS.ellipse, kind: "line" as const }]
              : []),
            { label: "Projection direction", color: COLORS.direction, kind: "dashed" },
          ]}
          empty={count === 0}
        >
          <ScatterCanvas3D
            layers={[
              { points: means, color: COLORS.means, radius: 2 },
              { points: latestMean, color: COLORS.latestMean, radius: 5 },
            ]}
            curves={[
              ...ellipsoid.map((points) => ({ points, color: COLORS.ellipsoid, width: 1 })),
              { points: directionLine, color: COLORS.direction, dashed: true, width: 1.5 },
            ]}
            domains={meansDomain}
            labels={meanLabels}
            rotation={rotation}
            onRotate={setRotation}
            equalAspect={equalAspect}
          />
        </ChartCard>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {PAIRS.map(([i, j]) => {
          const pairTheory = finiteVar[i] && finiteVar[j];
          return (
            <ChartCard
              key={`${i}${j}`}
              title={`X̄${SUB[i]} vs X̄${SUB[j]}`}
              description={
                pairTheory
                  ? `The means seen flat, ignoring X̄${SUB[3 - i - j]}. Any two coordinates of a 3D normal are a 2D normal, so 95% should fall in this ellipse.`
                  : `The means seen flat, ignoring X̄${SUB[3 - i - j]}. No ellipse: this pair includes a Cauchy coordinate.`
              }
              empty={count === 0}
            >
              <ScatterCanvas
                layers={[{ points: means.map((m) => [m[i], m[j]]), color: COLORS.means, radius: 1.8 }]}
                curves={
                  pairTheory
                    ? [{ points: ellipsePoints([parent.mean[i], parent.mean[j]], sub(theoryCov, [i, j]), pairR2), color: COLORS.ellipse }]
                    : []
                }
                xDomain={meansDomain[i]}
                yDomain={meansDomain[j]}
                xLabel={meanLabels[i]}
                yLabel={meanLabels[j]}
                equalAspect={equalAspect}
                height={280}
              />
            </ChartCard>
          );
        })}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Projection onto any direction"
          description={
            <>
              Project each mean onto the dashed direction in the 3D means plot. The CLT says every such projection is a
              normal bell curve (the Cramér–Wold theorem). Turning and tilting covers every direction in 3D; turn 0° and
              tilt 0° is just X̄₁ on its own.{" "}
              {hasJointTheory ? (
                <>
                  Predicted: N({fmt(projMean, 3)}, {fmt(projSd, 3)}²).
                </>
              ) : (
                "With a Cauchy coordinate there's no normal prediction."
              )}
            </>
          }
          legend={[
            { label: "Projected sample means", color: COLORS.meanBars, kind: "bar" },
            ...(hasJointTheory ? [{ label: "CLT prediction", color: COLORS.ellipse, kind: "line" as const }] : []),
          ]}
          empty={count === 0}
        >
          <div className="mb-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <div className="flex items-baseline justify-between gap-2">
                <Label htmlFor="azimuth">Turn (around X₃)</Label>
                <span className="text-sm font-semibold tabular-nums">{azimuth}°</span>
              </div>
              <Slider id="azimuth" value={[azimuth]} min={0} max={359} step={1} className="mt-3" onValueChange={(v) => setAzimuth(v[0])} />
            </div>
            <div>
              <div className="flex items-baseline justify-between gap-2">
                <Label htmlFor="elevation">Tilt (toward X₃)</Label>
                <span className="text-sm font-semibold tabular-nums">{elevation}°</span>
              </div>
              <Slider id="elevation" value={[elevation]} min={-90} max={90} step={1} className="mt-3" onValueChange={(v) => setElevation(v[0])} />
            </div>
          </div>
          <DensityHistogram
            data={projection}
            xDomain={projDomain}
            xLabel="aᵀX̄  (position along the direction)"
            curvePeak={hasJointTheory ? normalPdf(0, 0, projSd) : 0}
            barColor={COLORS.meanBars}
            curveColor={COLORS.ellipse}
            height={200}
          />
        </ChartCard>

        <ChartCard
          title="Distance from the centre"
          description={
            <>
              Squared Mahalanobis distance of each mean from μ, which accounts for the ellipsoid&apos;s shape. If the means
              are 3D normal, these follow a χ² distribution with 3 degrees of freedom. This is the check that keeps working
              in any number of dimensions.
            </>
          }
          legend={
            hasJointTheory
              ? [
                  { label: "Distances of sample means", color: COLORS.meanBars, kind: "bar" },
                  { label: "χ²₃ prediction", color: COLORS.ellipse, kind: "line" },
                  { label: "Edge of the 95% ellipsoid", color: "#334155", kind: "dashed" },
                ]
              : undefined
          }
          empty={hasJointTheory && count === 0}
        >
          {hasJointTheory ? (
            <DensityHistogram
              data={chiSq}
              xDomain={[0, chiSqMax]}
              xLabel="Squared distance  (X̄ − μ)ᵀ (Σ/n)⁻¹ (X̄ − μ)"
              curvePeak={chiSqPdf(1, D)}
              barColor={COLORS.meanBars}
              curveColor={COLORS.ellipse}
              height={266}
            >
              <ReferenceLine x={r2} stroke="#334155" strokeDasharray="5 4" />
            </DensityHistogram>
          ) : (
            <p className="flex h-[266px] items-center justify-center px-6 text-center text-sm text-muted-foreground">
              Not available: this distance is measured in units of Σ, and a Cauchy coordinate has infinite variance.
            </p>
          )}
        </ChartCard>
      </div>

      <StatsTable rows={statsRows} />
    </AppShell>
  );
};

export default Multivariate3D;
