"use client";

import { useEffect, useRef, useState } from "react";

export function useThemeColors() {
  const read = () => {
    if (typeof window === "undefined") {
      return {
        ink: "#16202A",
        secondary: "#52606D",
        divider: "#D5DBE1",
        accent: "#2450B2",
        up: "#0F7B5F",
        down: "#B4382F",
      };
    }
    const styles = getComputedStyle(document.documentElement);
    return {
      ink: styles.getPropertyValue("--ink").trim() || "#16202A",
      secondary: styles.getPropertyValue("--secondary").trim() || "#52606D",
      divider: styles.getPropertyValue("--divider").trim() || "#D5DBE1",
      accent: styles.getPropertyValue("--accent").trim() || "#2450B2",
      up: styles.getPropertyValue("--up").trim() || "#0F7B5F",
      down: styles.getPropertyValue("--down").trim() || "#B4382F",
    };
  };

  const [palette, setPalette] = useState(read);

  useEffect(() => {
    setPalette(read());
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => setPalette(read());
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return palette;
}

export function buildLayout(
  ytitle: string,
  extra: Record<string, unknown> = {}
): Record<string, unknown> {
  const xaxisExtra = (extra.xaxis as Record<string, unknown>) || {};
  const yaxisExtra = (extra.yaxis as Record<string, unknown>) || {};
  return {
    height: (extra.height as number) || 320,
    margin: (extra.margin as Record<string, number>) || {
      l: 54,
      r: 16,
      t: 12,
      b: 36,
    },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "var(--font-sans), system-ui, sans-serif", size: 13 },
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
    ...(extra.shapes ? { shapes: extra.shapes } : {}),
    legend: { orientation: "h", y: (extra.legendY as number) ?? -0.22 },
  };
}

export function Plot({
  id,
  data,
  layout,
  ariaLabel,
}: {
  id?: string;
  data: Record<string, unknown>[];
  layout: Record<string, unknown>;
  ariaLabel: string;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const palette = useThemeColors();

  useEffect(() => {
    let active = true;
    let plotlyInstance: typeof import("plotly.js-dist-min") | null = null;
    const el = ref.current;
    if (!el) return;

    import("plotly.js-dist-min").then((Plotly) => {
      if (!active || !ref.current) return;
      plotlyInstance = Plotly;
      const themed = {
        ...layout,
        font: { ...(layout.font as object), color: palette.secondary },
        xaxis: {
          ...(layout.xaxis as object),
          gridcolor: palette.divider,
          linecolor: palette.divider,
          spikecolor: palette.divider,
        },
        yaxis: {
          ...(layout.yaxis as object),
          gridcolor: palette.divider,
          zerolinecolor: palette.divider,
          spikecolor: palette.divider,
        },
        ...(layout.yaxis2
          ? {
              yaxis2: {
                ...(layout.yaxis2 as object),
                gridcolor: palette.divider,
                zerolinecolor: palette.divider,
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
  }, [data, layout, palette]);

  return <div id={id} ref={ref} role="img" aria-label={ariaLabel} />;
}
