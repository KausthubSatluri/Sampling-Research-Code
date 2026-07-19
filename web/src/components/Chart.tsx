import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";

const Plot = createPlotlyComponent(Plotly);

export const COLORWAY = ["#e8783f", "#4da3e8", "#3fbfae", "#b07fd6", "#e0c04a",
                         "#8a9aa5", "#ef8a6e", "#6db4d8", "#8fc46e", "#d6a0ab"];

export const darkLayout = (overrides: any = {}) => ({
  template: "plotly_dark",
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#e6e9f0" },
  colorway: COLORWAY,
  margin: { l: 55, r: 15, t: 15, b: 45 },
  ...overrides,
});

export default Plot;
