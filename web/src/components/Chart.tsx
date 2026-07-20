import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";

const Plot = createPlotlyComponent(Plotly);

export const COLORWAY = ["#ef8348", "#4da3e8", "#3fbfae", "#b07fd6", "#e0c04a",
                         "#8a9aa5", "#ef8a6e", "#6db4d8", "#8fc46e", "#d6a0ab"];

const GRID = "#1c2434";
const FONT = { color: "#e8ebf2", family: "Inter, -apple-system, sans-serif", size: 12.5 };

const axisDefaults = {
  gridcolor: GRID,
  zeroline: false,
  linecolor: GRID,
  ticks: "outside" as const,
  tickcolor: GRID,
  tickfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11 },
};

export const darkLayout = (overrides: any = {}) => ({
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: FONT,
  colorway: COLORWAY,
  margin: { l: 55, r: 15, t: 15, b: 45 },
  hoverlabel: {
    bgcolor: "#1a2130", bordercolor: "#2f3a52",
    font: { family: "JetBrains Mono, ui-monospace, monospace", size: 12, color: "#e8ebf2" },
  },
  ...overrides,
  xaxis: { ...axisDefaults, ...overrides.xaxis },
  yaxis: { ...axisDefaults, ...overrides.yaxis },
});

export default Plot;
