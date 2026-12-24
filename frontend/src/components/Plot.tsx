"use client";

import { useEffect, useRef } from "react";

export const CHART_COLORS = [
  "#2a78d6",
  "#eb6834",
  "#1baf7a",
  "#eda100",
  "#e87ba4",
  "#008300",
];

export function buildLayout(
  title: string,
  ytitle: string,
  extra: Record<string, unknown> = {}
): Record<string, unknown> {
  const xaxisExtra = (extra.xaxis as Record<string, unknown>) || {};
  const yaxisExtra = (extra.yaxis as Record<string, unknown>) || {};
  return {
    title: { text: title, x: 0.01, xanchor: "left", font: { size: 16 } },
    height: (extra.height as number) || 360,
    margin: { l: 58, r: 20, t: 52, b: 44 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "system-ui, sans-serif" },
    hovermode: (extra.hovermode as string) || "x",
    xaxis: {
      rangeslider: { visible: false },
      showspikes: true,
      spikemode: "across",
      spikesnap: "cursor",
      spikethickness: 1,
      ...xaxisExtra,
    },
    yaxis: {
      title: ytitle,
      showspikes: true,
      spikemode: "across",
      spikethickness: 1,
      ...yaxisExtra,
    },
    ...(extra.yaxis2 ? { yaxis2: extra.yaxis2 } : {}),
    legend: { orientation: "h", y: (extra.legendY as number) ?? -0.22 },
  };
}

export function Plot({
  id,
  data,
  layout,
}: {
  id?: string;
  data: Record<string, unknown>[];
  layout: Record<string, unknown>;
}) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    let plotlyInstance: typeof import("plotly.js-dist-min") | null = null;
    const el = ref.current;
    if (!el) return;

    import("plotly.js-dist-min").then((Plotly) => {
      if (!active || !ref.current) return;
      plotlyInstance = Plotly;
      const styles = getComputedStyle(document.documentElement);
      const grid = styles.getPropertyValue("--grid").trim();
      const axis = styles.getPropertyValue("--axis").trim();
      const secondary = styles.getPropertyValue("--secondary").trim();
      const themed = {
        ...layout,
        font: { ...(layout.font as object), color: secondary },
        xaxis: {
          ...(layout.xaxis as object),
          gridcolor: grid,
          linecolor: axis,
          spikecolor: axis,
        },
        yaxis: {
          ...(layout.yaxis as object),
          gridcolor: grid,
          zerolinecolor: axis,
          spikecolor: axis,
        },
        ...(layout.yaxis2
          ? {
              yaxis2: {
                ...(layout.yaxis2 as object),
                gridcolor: grid,
                zerolinecolor: axis,
              },
            }
          : {}),
      };
      Plotly.react(ref.current, data as never, themed as never, {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["lasso2d", "select2d"],
      });
    });

    return () => {
      active = false;
      if (plotlyInstance && el) {
        plotlyInstance.purge(el);
      }
    };
  }, [data, layout]);

  return (
    <div
      id={id}
      ref={ref}
      className="plot"
      role="img"
      aria-label={String((layout.title as { text?: string })?.text || "Chart")}
    />
  );
}
