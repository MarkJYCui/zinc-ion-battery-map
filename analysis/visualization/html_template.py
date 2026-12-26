"""Standalone self-contained HTML/CSS/JS shell template for Plotly characterization dashboards.

Decouples the 432-LOC HTML/CSS/JS container and SVG legend-repair runtime from Python
trace/metric generation logic.
"""

from __future__ import annotations

from typing import Any, Dict, List

from analysis.visualization.common import (
    esc,
    safe_json_for_script,
    sanitize_filename_stem,
)
from models import ElectrochemicalAnalysisReport

DASHBOARD_CSS = """
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 24px;
            background-color: #f8f9fa;
            color: #212529;
        }
        .header {
            background: linear-gradient(135deg, #1f4037, #99f2c8);
            color: white;
            padding: 20px 30px;
            border-radius: 8px;
            margin-bottom: 24px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .header h1 { margin: 0 0 8px 0; font-size: 24px; }
        .header p { margin: 0; opacity: 0.9; font-size: 14px; }
        .metrics-card {
            background: white;
            border: 1px solid #e9ecef;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 24px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }
        .metrics-card h3 { margin-top: 0; color: #1f4037; border-bottom: 2px solid #e9ecef; padding-bottom: 8px; }
        .plot-container { display: flex; flex-direction: column; gap: 24px; }
        .plot-box {
            background: white;
            border: 1px solid #e9ecef;
            border-radius: 8px;
            padding: 16px;
            min-height: 450px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }
        .plot-toolbar-wrapper {
            display: flex;
            flex-direction: column;
            gap: 8px;
            margin-bottom: 8px;
        }
        .plot-toolbar {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }
        .plot-diag-banner {
            background-color: #fff5f5;
            color: #c92a2a;
            border: 1px solid #ffa8a8;
            border-left: 4px solid #e03131;
            border-radius: 6px;
            padding: 7px 12px;
            font-size: 12.5px;
            font-weight: 600;
            line-height: 1.4;
            word-break: break-word;
        }
        .plot-offline-notice {
            padding: 24px;
            color: #6c757d;
            text-align: center;
            font-size: 14px;
        }
        .plot-range-btn {
            background: #f1f5f9;
            color: #000000;
            border: 1px solid #cbd5e1;
            border-radius: 5px;
            padding: 5px 12px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
            transition: background 0.15s ease, border-color 0.15s ease;
        }
        .plot-range-btn:hover {
            background: #e2e8f0;
            border-color: #94a3b8;
        }
        .plot-range-btn.active {
            background: #0284c7;
            color: #ffffff;
            border-color: #0284c7;
        }
        /* Prevent SVG legend clipPath from truncating legend labels when rendered inside hidden tabs */
        .js-plotly-plot .legend .scrollbox,
        .plotly .legend .scrollbox,
        .js-plotly-plot g.legend {
            clip-path: none !important;
            overflow: visible !important;
        }
        .footer {
            margin-top: 40px;
            text-align: center;
            font-size: 12px;
            color: #6c757d;
        }
""".strip("\n")

DASHBOARD_JS = """
        function setPlotVtRange(btn, divId, rangeArr, autoRange) {
            if (btn && btn.parentElement) {
                var btns = btn.parentElement.querySelectorAll('.plot-range-btn');
                for (var i = 0; i < btns.length; i++) {
                    btns[i].classList.remove('active');
                }
                btn.classList.add('active');
            }
            if (typeof Plotly !== 'undefined') {
                if (autoRange) {
                    Plotly.relayout(divId, {'xaxis.range': rangeArr, 'xaxis.autorange': true});
                } else {
                    Plotly.relayout(divId, {'xaxis.range': rangeArr, 'xaxis.autorange': false});
                }
            }
        }

        function canMeasureSvgText() {
            try {
                if (window.frameElement) {
                    var fr = window.frameElement.getBoundingClientRect();
                    if (fr.width <= 10 || fr.height <= 10) {
                        return false;
                    }
                }
            } catch (e) {}
            var firstPlot = document.querySelector('[id^="plot_"]');
            if (!firstPlot || firstPlot.offsetWidth <= 50) return false;
            var probe = document.getElementById('__plotly_bbox_probe_text__');
            if (probe && probe.getBBox) {
                try {
                    var bb = probe.getBBox();
                    if (!bb || bb.width <= 10) return false;
                } catch (e) {
                    return false;
                }
            }
            return true;
        }

        function repairSvgLegendsInDom() {
            var allPlots = document.querySelectorAll('[id^="plot_"]');
            for (var p = 0; p < allPlots.length; p++) {
                var el = allPlots[p];
                var clipRects = el.querySelectorAll('clipPath[id*="legend"] rect');
                for (var c = 0; c < clipRects.length; c++) {
                    clipRects[c].setAttribute('width', '2400');
                    clipRects[c].setAttribute('height', '400');
                }
                var clipNodes = el.querySelectorAll('g.legend, g.legend .scrollbox');
                for (var cn = 0; cn < clipNodes.length; cn++) {
                    clipNodes[cn].removeAttribute('clip-path');
                }
                var legend = el.querySelector('g.legend');
                if (!legend) continue;
                var traces = legend.querySelectorAll('g.traces');
                if (!traces || traces.length < 2) continue;

                var cursorX = 0;
                var baseRowY = null;
                var changed = false;

                for (var i = 0; i < traces.length; i++) {
                    var tr = traces[i];
                    var tf = tr.getAttribute('transform') || 'translate(0, 14.5)';
                    var m = tf.match(/translate\\(\\s*([0-9.\\-]+)[\\s,]+([0-9.\\-]+)/);
                    var curX = m ? parseFloat(m[1]) : 0;
                    var curY = m ? parseFloat(m[2]) : 14.5;
                    if (baseRowY === null) baseRowY = curY;

                    var txtNode = tr.querySelector('text.legendtext');
                    var txtStr = txtNode ? (txtNode.textContent || '').trim() : '';
                    var measuredW = 0;
                    if (txtNode) {
                        try {
                            if (txtNode.getComputedTextLength) {
                                measuredW = Math.max(measuredW, txtNode.getComputedTextLength());
                            }
                        } catch (e) {}
                        try {
                            if (txtNode.getBBox) {
                                measuredW = Math.max(measuredW, txtNode.getBBox().width);
                            }
                        } catch (e) {}
                    }
                    var minCharW = txtStr.length * 7.4;
                    var effectiveTextW = Math.max(measuredW, minCharW, 60);
                    var itemW = Math.ceil(effectiveTextW + 58);

                    var toggleRect = tr.querySelector('rect.legendtoggle');
                    if (toggleRect) {
                        toggleRect.setAttribute('width', String(Math.ceil(effectiveTextW + 48)));
                    }

                    if (i > 0 && Math.abs(curY - baseRowY) < 12) {
                        if (curX < cursorX - 2) {
                            curX = cursorX;
                            tr.setAttribute('transform', 'translate(' + curX + ',' + baseRowY + ')');
                            changed = true;
                        }
                    }
                    cursorX = curX + itemW;
                }

                var totalLegendW = Math.max(cursorX, 180);
                var bgRect = legend.querySelector('rect.bg');
                if (bgRect) {
                    var oldBgW = parseFloat(bgRect.getAttribute('width') || '0');
                    if (oldBgW < totalLegendW) {
                        bgRect.setAttribute('width', String(totalLegendW));
                        changed = true;
                    }
                }

                if (changed) {
                    var legTf = legend.getAttribute('transform') || '';
                    var lm = legTf.match(/translate\\(\\s*([0-9.\\-]+)[\\s,]+([0-9.\\-]+)/);
                    var legY = lm ? parseFloat(lm[2]) : 0;
                    var dragRect = el.querySelector('.nsewdrag');
                    var plotLeft = dragRect ? parseFloat(dragRect.getAttribute('x') || '65') : 65;
                    var plotW = dragRect ? parseFloat(dragRect.getAttribute('width') || '0') : 0;
                    if (plotW <= 50) {
                        plotW = Math.max(200, (el.clientWidth || 650) - 95);
                    }
                    var plotCenter = plotLeft + plotW / 2;
                    var newLegX = Math.max(10, Math.round(plotCenter - totalLegendW / 2));
                    legend.setAttribute('transform', 'translate(' + newLegX + ',' + legY + ')');
                }
            }
        }

        function hasCollapsedLegendOrBBox() {
            for (var i = 0; i < __MAP_PLOT_SPECS__.length; i++) {
                var el = document.getElementById(__MAP_PLOT_SPECS__[i].divId);
                if (!el) continue;
                var traces = el.querySelectorAll('g.legend g.traces');
                if (traces && traces.length >= 2) {
                    var bg = el.querySelector('g.legend rect.bg');
                    var bgW = bg ? parseFloat(bg.getAttribute('width') || '0') : 0;
                    if (bgW < 220) return true;
                    var tr1 = traces[1].getAttribute('transform') || '';
                    var m = tr1.match(/translate\\(\\s*([0-9.\\-]+)/);
                    if (m && parseFloat(m[1]) < 150) {
                        return true;
                    }
                }
            }
            return false;
        }

        function attachAfterPlotListeners() {
            var allPlots = document.querySelectorAll('[id^="plot_"]');
            for (var i = 0; i < allPlots.length; i++) {
                var el = allPlots[i];
                if (el && typeof el.on === 'function' && !el.__hasLegendRepairListener__) {
                    el.__hasLegendRepairListener__ = true;
                    el.on('plotly_afterplot', function() {
                        repairSvgLegendsInDom();
                    });
                }
            }
        }

        function renderAllPlotsFromSpecs(purgeFirst) {
            if (typeof Plotly === 'undefined') {
                for (var k = 0; k < __MAP_PLOT_SPECS__.length; k++) {
                    var fallbackEl = document.getElementById(__MAP_PLOT_SPECS__[k].divId);
                    if (fallbackEl && !fallbackEl.innerHTML) {
                        fallbackEl.innerHTML = '<div class="plot-offline-notice">Interactive Plotly.js library could not be loaded (offline environment).</div>';
                    }
                }
                return;
            }
            if (purgeFirst && Plotly.Drawing && Plotly.Drawing.savedBBoxes) {
                Plotly.Drawing.savedBBoxes = {};
            }
            for (var i = 0; i < __MAP_PLOT_SPECS__.length; i++) {
                var spec = __MAP_PLOT_SPECS__[i];
                var el = document.getElementById(spec.divId);
                if (!el) continue;
                try {
                    if (purgeFirst) {
                        Plotly.purge(el);
                    }
                    var layoutCopy = Object.assign({}, spec.layout);
                    Plotly.newPlot(el, spec.data, layoutCopy, {responsive: true});
                } catch (e) {}
            }
            attachAfterPlotListeners();
            repairSvgLegendsInDom();
        }

        function rebuildAllPlotsClean() {
            renderAllPlotsFromSpecs(true);
        }

        var __initialVisible__ = canMeasureSvgText();
        renderAllPlotsFromSpecs(false);

        var __replottedWhenVisible__ = __initialVisible__ && !hasCollapsedLegendOrBBox();
        var __lastContainerWidth__ = 0;
        var __pollTimer__ = null;
        var __pollTicks__ = 0;

        function stopPollTimer() {
            if (__pollTimer__ !== null) {
                clearInterval(__pollTimer__);
                __pollTimer__ = null;
            }
        }

        function checkAndRepairPlots() {
            repairSvgLegendsInDom();
            if (!canMeasureSvgText()) return;
            var firstPlot = document.querySelector('[id^="plot_"]');
            var curW = firstPlot ? firstPlot.offsetWidth : 0;
            if (!__replottedWhenVisible__ || hasCollapsedLegendOrBBox()) {
                __lastContainerWidth__ = curW;
                __replottedWhenVisible__ = true;
                rebuildAllPlotsClean();
            } else if (__lastContainerWidth__ > 0 && Math.abs(curW - __lastContainerWidth__) > 15) {
                __lastContainerWidth__ = curW;
                if (typeof Plotly !== 'undefined' && Plotly.Plots && Plotly.Plots.resize) {
                    for (var i = 0; i < __MAP_PLOT_SPECS__.length; i++) {
                        var el = document.getElementById(__MAP_PLOT_SPECS__[i].divId);
                        if (el) {
                            try { Plotly.Plots.resize(el); } catch (e) {}
                        }
                    }
                }
            } else if (__lastContainerWidth__ === 0) {
                __lastContainerWidth__ = curW;
            }
            repairSvgLegendsInDom();
            if (__replottedWhenVisible__ && !hasCollapsedLegendOrBBox()) {
                stopPollTimer();
            }
        }

        if (!__replottedWhenVisible__) {
            __pollTimer__ = setInterval(function() {
                __pollTicks__ += 1;
                checkAndRepairPlots();
                if (__pollTicks__ >= 150) {
                    stopPollTimer();
                }
            }, 200);
        }

        window.addEventListener('resize', function() {
            setTimeout(checkAndRepairPlots, 80);
        });

        if (typeof ResizeObserver !== 'undefined') {
            var ro = new ResizeObserver(function() {
                checkAndRepairPlots();
            });
            var plotNodes = document.querySelectorAll('[id^="plot_"]');
            for (var j = 0; j < plotNodes.length; j++) {
                ro.observe(plotNodes[j]);
            }
        }
""".strip("\n")


def render_dashboard_html(
    report: ElectrochemicalAnalysisReport,
    summary_card_html: str,
    plots: List[Dict[str, Any]],
) -> str:
    """Assemble the hardened single-payload standalone HTML dashboard document."""
    plot_divs: List[str] = []
    spec_objects: List[Dict[str, Any]] = []

    for p in plots:
        div_id = sanitize_filename_stem(p["div_id"], default="plot_div")
        toolbar = str(p.get("toolbar_html") or "")
        if toolbar:
            plot_divs.append(
                f'<div class="plot-box">{toolbar}'
                f'<div id="{div_id}" style="min-height: 430px; width: 100%;"></div></div>'
            )
        else:
            plot_divs.append(f'<div id="{div_id}" class="plot-box"></div>')
        spec_objects.append({
            "divId": div_id,
            "data": p["data"],
            "layout": p["layout"],
        })

    divs_html = "\n".join(plot_divs)
    specs_json = safe_json_for_script(spec_objects)

    tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
    esc_sample_id = esc(report.sample_id)
    esc_tech = esc(tech_val)
    esc_file_source = esc(report.file_source)
    esc_created_at = esc(report.created_at if report.created_at else "N/A")

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '    <meta charset="UTF-8">\n'
        '    <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f"    <title>ZIB Characterization Report - {esc_sample_id}</title>\n"
        '    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>\n'
        "    <style>\n"
        f"{DASHBOARD_CSS}\n"
        "    </style>\n"
        "</head>\n"
        "<body>\n"
        '    <svg id="__plotly_bbox_probe_svg__" style="position:fixed;top:-9999px;left:-9999px;width:200px;height:40px;visibility:hidden;pointer-events:none;">\n'
        '        <text id="__plotly_bbox_probe_text__" font-size="12">Overpotential Hysteresis</text>\n'
        "    </svg>\n"
        '    <div class="header">\n'
        "        <h1>Autonomous ZIB Electrochemical Characterization Report</h1>\n"
        f"        <p><strong>Sample ID:</strong> {esc_sample_id} | <strong>Technique:</strong> {esc_tech} | <strong>Source:</strong> {esc_file_source}</p>\n"
        "    </div>\n\n"
        f"    {summary_card_html}\n\n"
        '    <div class="plot-container">\n'
        f"        {divs_html}\n"
        "    </div>\n\n"
        "    <script>\n"
        f"        var __MAP_PLOT_SPECS__ = {specs_json};\n\n"
        f"{DASHBOARD_JS}\n"
        "    </script>\n\n"
        '    <div class="footer">\n'
        f"        Materials Acceleration Platform (MAP) for Aqueous Zinc-Ion Batteries • Generated autonomously on {esc_created_at}\n"
        "    </div>\n"
        "</body>\n"
        "</html>\n"
    )


__all__ = [
    "DASHBOARD_CSS",
    "DASHBOARD_JS",
    "render_dashboard_html",
]
