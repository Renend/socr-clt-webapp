import { useState, useCallback, useRef, useEffect } from "react";
import { toast } from "sonner";
import { vecMean, type ParentDistribution, type Vec } from "@/lib/multivariate";

// Slider 1..100 → roughly 1.6 to 1300 samples per second
export const samplesPerSecond = (speed: number) => 1.5 * Math.pow(1.07, speed);

// Runs the multivariate CLT simulation: repeatedly draw a sample of `sampleSize` points from
// `parent` and record its mean vector, animated at `speed` until `numSamples` means exist.
export function useMeansSimulation(parent: ParentDistribution, sampleSize: number, numSamples: number, speed: number) {
  const [isRunning, setIsRunning] = useState(false);
  // Sample data lives in refs (mutated in place); `count` triggers re-renders
  const [count, setCount] = useState(0);
  const meansRef = useRef<Vec[]>([]);
  const lastSampleRef = useRef<Vec[]>([]);

  const reset = useCallback(() => {
    setIsRunning(false);
    meansRef.current = [];
    lastSampleRef.current = [];
    setCount(0);
  }, []);

  // Means drawn with a different population or n would mix two different sampling distributions
  useEffect(() => {
    reset();
  }, [parent, sampleSize, reset]);

  const drawOneSample = useCallback(() => {
    const sample = Array.from({ length: sampleSize }, () => parent.sample());
    lastSampleRef.current = sample;
    meansRef.current.push(vecMean(sample));
  }, [parent, sampleSize]);

  useEffect(() => {
    if (!isRunning) return;
    let frame: number;
    let last = performance.now();
    let pending = 1; // draw the first sample immediately
    const rate = samplesPerSecond(speed);

    const tick = (now: number) => {
      pending += ((now - last) / 1000) * rate;
      last = now;
      const k = Math.min(Math.floor(pending), numSamples - meansRef.current.length);
      pending -= Math.floor(pending);
      for (let i = 0; i < k; i++) drawOneSample();
      if (k > 0) setCount(meansRef.current.length);

      if (meansRef.current.length >= numSamples) {
        setIsRunning(false);
        toast.success(`Completed ${numSamples} samples of size ${sampleSize}`);
        return;
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [isRunning, speed, numSamples, sampleSize, drawOneSample]);

  const toggle = () => {
    // Play after a finished run starts a fresh one
    if (!isRunning && meansRef.current.length >= numSamples) {
      meansRef.current = [];
      setCount(0);
    }
    setIsRunning((prev) => !prev);
  };

  const step = () => {
    setIsRunning(false);
    if (meansRef.current.length >= numSamples) return;
    drawOneSample();
    setCount(meansRef.current.length);
  };

  return {
    count,
    isRunning,
    means: meansRef.current,
    lastSample: count > 0 ? lastSampleRef.current : [],
    toggle,
    step,
    reset,
  };
}

// Download the sample means as CSV, one row per sample
export function downloadMeansCsv(means: Vec[], columns: string[], filename: string) {
  const rows = means.map((m, i) => [i + 1, ...m].join(","));
  const csv = [["sample", ...columns].join(","), ...rows].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
