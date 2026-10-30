import React, { useEffect, useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import ScatterCanvas from "@/components/ScatterCanvas";
import { formatNumber as fmt } from "@/components/StatsTable";
import { copulaFamilies, findCopula, marginals, type CopulaSpec } from "@/lib/copula";
import type { Vec } from "@/lib/multivariate";

interface CopulaBuilderProps {
  spec: CopulaSpec;
  onChange: (spec: CopulaSpec) => void;
  // Percentile pairs (U₁, U₂) drawn from the current copula
  uniformCloud: Vec[];
}

const COPULA_DOT = "rgba(13, 148, 136, 0.3)";
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

// Pick a shape for each coordinate and a copula linking them; shows the copula on its own
const CopulaBuilder: React.FC<CopulaBuilderProps> = ({ spec, onChange, uniformCloud }) => {
  const family = findCopula(spec.family);
  // The slider moves freely; the population (and its pilot simulation) only updates on release
  const [tauDraft, setTauDraft] = useState(spec.tau);
  useEffect(() => setTauDraft(spec.tau), [spec.tau]);

  const setMarginal = (i: number, value: string) => {
    const next = [...spec.marginals] as [string, string];
    next[i] = value;
    onChange({ ...spec, marginals: next });
  };

  const setFamily = (value: string) => {
    const f = findCopula(value);
    onChange({ ...spec, family: value, tau: clamp(spec.tau, f.tauMin, f.tauMax) });
  };

  const param = family.parameter(tauDraft);
  const fixed = family.tauMin === family.tauMax;

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-lg">Build a population from a copula</CardTitle>
        <p className="text-sm text-muted-foreground max-w-3xl">
          A copula splits a 2D population into two separate choices: the shape of each coordinate on its own, and how
          the two are linked. The square on the right shows only the link. Each dot is one data point&apos;s pair of
          percentiles: (how high X₁ ranks, how high X₂ ranks).
        </p>
      </CardHeader>
      <CardContent className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {[0, 1].map((i) => (
              <div key={i}>
                <Label htmlFor={`marginal-${i}`}>Shape of X{i === 0 ? "₁" : "₂"}</Label>
                <Select value={spec.marginals[i]} onValueChange={(v) => setMarginal(i, v)}>
                  <SelectTrigger id={`marginal-${i}`} className="mt-2 w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {marginals.map((m) => (
                      <SelectItem key={m.value} value={m.value}>
                        {m.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <p className="mt-2 text-sm text-muted-foreground">
                  {marginals.find((m) => m.value === spec.marginals[i])?.description}
                </p>
              </div>
            ))}
          </div>

          <div>
            <Label htmlFor="copula-family">How they&apos;re linked (copula)</Label>
            <Select value={spec.family} onValueChange={setFamily}>
              <SelectTrigger id="copula-family" className="mt-2 w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {copulaFamilies.map((c) => (
                  <SelectItem key={c.value} value={c.value}>
                    {c.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p className="mt-2 text-sm text-muted-foreground">{family.description}</p>
          </div>

          <div>
            <div className="flex items-baseline justify-between gap-2">
              <Label htmlFor="copula-tau">Strength of the link (Kendall&apos;s τ)</Label>
              <span className="text-sm font-semibold tabular-nums">
                {fixed ? "0" : `τ = ${tauDraft.toFixed(2)}  (${param.symbol} = ${fmt(param.value, 3)})`}
              </span>
            </div>
            <Slider
              id="copula-tau"
              value={[fixed ? 0 : tauDraft]}
              min={fixed ? -0.9 : family.tauMin}
              max={fixed ? 0.9 : family.tauMax}
              step={0.05}
              disabled={fixed}
              className="mt-4"
              onValueChange={(v) => setTauDraft(v[0])}
              onValueCommit={(v) => onChange({ ...spec, tau: v[0] })}
            />
            <p className="mt-3 text-sm text-muted-foreground">
              τ runs from −1 to 1. At 0 there&apos;s no link; near 1, a high X₁ almost always comes with a high X₂; below
              0, a high X₁ tends to come with a low X₂.
              {family.tauMin === 0 && !fixed && ` ${family.label} only allows positive links.`}
            </p>
          </div>
        </div>

        <div>
          <ScatterCanvas
            layers={[{ points: uniformCloud, color: COPULA_DOT, radius: 1.8 }]}
            xDomain={[0, 1]}
            yDomain={[0, 1]}
            xLabel="U₁ = percentile of X₁"
            yLabel="U₂ = percentile of X₂"
            height={320}
            equalAspect
          />
        </div>
      </CardContent>
    </Card>
  );
};

export default CopulaBuilder;
