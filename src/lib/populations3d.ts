// Ready-made 3D populations for the 3D CLT page, each with its exact mean and covariance.
// (Copula-built ones come from buildCopulaPopulation.)

import { randn, type ParentDistribution } from "@/lib/multivariate";

// Shell radius ~ Uniform(SHELL_INNER, SHELL_OUTER), direction uniform on the sphere
const SHELL_INNER = 0.8;
const SHELL_OUTER = 1.0;
const shellR2 = (SHELL_INNER ** 2 + SHELL_INNER * SHELL_OUTER + SHELL_OUTER ** 2) / 3; // E[r²]

// Two equally weighted round clusters centred at ±CLUSTER_CENTER
const CLUSTER_CENTER = [1.5, 1, 0.5];
const CLUSTER_SD = 0.3;

export const parentDistributions3D: ParentDistribution[] = [
  {
    value: "uniform-cube",
    label: "Uniform in a cube",
    description: "Every point in the unit cube is equally likely. Flat, with sharp edges and corners.",
    sample: () => [Math.random(), Math.random(), Math.random()],
    mean: [0.5, 0.5, 0.5],
    cov: [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 / 12 : 0))),
    domain: [[-0.1, 1.1], [-0.1, 1.1], [-0.1, 1.1]],
  },
  {
    value: "shell",
    label: "Hollow sphere (shell)",
    description: "Points in a thin spherical shell. The mean (0, 0, 0) is in the empty middle, where no data point can land.",
    sample: () => {
      const g = [randn(), randn(), randn()];
      const len = Math.hypot(...g);
      const r = SHELL_INNER + (SHELL_OUTER - SHELL_INNER) * Math.random();
      return g.map((v) => (r * v) / len);
    },
    mean: [0, 0, 0],
    // By symmetry each coordinate gets a third of E[r²]
    cov: [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? shellR2 / 3 : 0))),
    domain: [[-1.2, 1.2], [-1.2, 1.2], [-1.2, 1.2]],
  },
  {
    value: "two-clusters",
    label: "Two clusters",
    description: "A 50/50 mix of two separated groups. Bimodal, and correlated through the cluster positions.",
    sample: () => {
      const s = Math.random() < 0.5 ? -1 : 1;
      return CLUSTER_CENTER.map((c) => s * c + CLUSTER_SD * randn());
    },
    mean: [0, 0, 0],
    // Σ = c cᵀ + σ² I
    cov: CLUSTER_CENTER.map((ci, i) => CLUSTER_CENTER.map((cj, j) => ci * cj + (i === j ? CLUSTER_SD ** 2 : 0))),
    domain: [[-2.6, 2.6], [-2, 2], [-1.6, 1.6]],
  },
];
