declare module "plotly.js-dist-min";
declare module "react-plotly.js/factory" {
  import * as React from "react";
  const createPlotlyComponent: (plotly: any) => React.ComponentType<{
    data: any[];
    layout?: any;
    config?: any;
    style?: React.CSSProperties;
    useResizeHandler?: boolean;
    onClick?: (event: any) => void;
  }>;
  export default createPlotlyComponent;
}
