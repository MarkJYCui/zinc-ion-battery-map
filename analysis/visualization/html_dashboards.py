"""Standalone interactive HTML dashboard renderer (`ElectrochemicalPlotEngine`).

Delegates trace/annotation/vline construction directly to `technique_figures` and `bo_figures`,
aligning `_render_{cv,lsv,eis}_dashboard` with `create_{cv,lsv,eis}_figure(s)` (fixing
previously missing CV onset vlines, LSV `E_corr`/HER vlines, and hardcoded template drift).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from analysis.visualization.bo_figures import (
    create_bo_convergence_figure,
    create_bo_surface_figure,
)
from analysis.visualization.common import (
    esc,
    figure_to_dashboard_spec,
    fmt_int,
    fmt_num,
    format_failure_mode_label,
    is_finite_num,
    sanitize_filename_stem,
)
from analysis.visualization.html_template import render_dashboard_html
from analysis.visualization.technique_figures import (
    compute_symmetric_window_info,
    create_asymmetric_figures,
    create_cv_figure,
    create_doe_design_figure,
    create_dqdv_figure,
    create_eis_figure,
    create_full_cell_figures,
    create_generic_figures,
    create_lsv_figures,
    create_ot2_heatmap_figure,
    create_pareto_figure,
    create_symmetric_figures,
)
from models import ElectrochemicalAnalysisReport, ElectrochemicalTechnique
from orchestration.scoring import resolve_active_symmetric_metric, resolve_full_cell_ee


class ElectrochemicalPlotEngine:
    """Renders standalone interactive electrochemical analysis dashboards and Plotly figures."""

    def __init__(self, output_dir: Union[str, Path] = "reports") -> None:
        # Defer directory creation until render_report() actually writes to disk (A6-07)
        self.output_dir = Path(output_dir)

    def render_html(self, report: ElectrochemicalAnalysisReport) -> str:
        """Render an interactive HTML dashboard completely in memory (zero disk writes)."""
        tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
        try:
            tech = ElectrochemicalTechnique(tech_val) if isinstance(tech_val, str) else tech_val
        except ValueError:
            tech = report.technique

        if tech == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC:
            return self._render_symmetric_dashboard(report)
        if tech == ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC:
            return self._render_asymmetric_dashboard(report)
        if tech == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL:
            return self._render_full_cell_dashboard(report)
        if tech == ElectrochemicalTechnique.LSV:
            return self._render_lsv_dashboard(report)
        if tech == ElectrochemicalTechnique.EIS:
            return self._render_eis_dashboard(report)
        if tech == ElectrochemicalTechnique.CV:
            return self._render_cv_dashboard(report)
        return self._render_generic_dashboard(report)

    def render_report(
        self,
        report: ElectrochemicalAnalysisReport,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Render and save an interactive HTML dashboard with path-traversal protection."""
        tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
        if output_path is None:
            safe_name = sanitize_filename_stem(report.sample_id, default="sample")
            safe_tech = sanitize_filename_stem(tech_val, default="analysis")
            base_dir = self.output_dir.resolve()
            out_file = (base_dir / f"{safe_name}_{safe_tech}_dashboard.html").resolve()
            if not out_file.is_relative_to(base_dir):
                raise ValueError(f"Resolved dashboard path escapes output_dir: {out_file}")
        else:
            out_file = Path(output_path)

        html_content = self.render_html(report)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        return out_file

    def _render_symmetric_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        symm = report.symmetric_cell
        info = compute_symmetric_window_info(report)
        raw_fail_mode = info["raw_fail_mode"]
        fail_mode_l = str(info["fail_mode_l"])
        has_failure = bool(info["has_failure"])
        t_window_max = info["t_window_max"]
        max_t_js = round(float(info["max_t"]), 4)
        init_24h_max = info["init_24h_max"]
        tts = symm.total_test_summary if symm else None

        if symm is None:
            status_badge = "<span style='color: #6c757d; font-weight: bold;'>NO DIAGNOSTIC DATA</span>"
        elif symm.short_circuit_detected or fail_mode_l in ("dendritic_short", "short_circuit"):
            status_badge = "<span style='color: #d9534f; font-weight: bold;'>DENDRITIC SHORT-CIRCUIT DETECTED</span>"
        elif symm.soft_short_detected or fail_mode_l == "soft_short":
            status_badge = "<span style='color: #d97706; font-weight: bold;'>SOFT SHORT-CIRCUIT DETECTED</span>"
        elif fail_mode_l in ("polarization_cut_off", "passivation"):
            status_badge = "<span style='color: #c92a2a; font-weight: bold;'>POLARIZATION CUT-OFF / PASSIVATION DETECTED</span>"
        elif fail_mode_l not in ("none", "", "null", "n/a"):
            status_badge = (
                f"<span style='color: #d9534f; font-weight: bold;'>"
                f"CELL FAILURE DETECTED ({esc(format_failure_mode_label(raw_fail_mode).upper())})"
                f"</span>"
            )
        else:
            status_badge = "<span style='color: #5cb85c; font-weight: bold;'>STABLE REVERSIBLE CYCLING</span>"

        diag_banner_html = ""
        if has_failure and symm is not None and is_finite_num(symm.failure_time_hours):
            t_fail_h = float(symm.failure_time_hours)
            diag_text = tts.get("diagnostic_message") if tts is not None else None
            if not diag_text:
                cyc_str = f"Cycle {symm.failure_cycle}" if symm.failure_cycle is not None else "Cycle N/A"
                if symm.short_circuit_detected or fail_mode_l in ("dendritic_short", "short_circuit"):
                    diag_text = f"Dendrite Short-Circuit Detected at {t_fail_h:.2f} h ({cyc_str}) - Potential < 5 mV"
                elif symm.soft_short_detected or fail_mode_l == "soft_short":
                    diag_text = f"Soft Short-Circuit Detected at {t_fail_h:.2f} h ({cyc_str})"
                elif fail_mode_l in ("polarization_cut_off", "passivation"):
                    diag_text = f"Polarization Cut-Off / Passivation Detected at {t_fail_h:.2f} h ({cyc_str})"
                else:
                    diag_text = (
                        f"Failure Detected at {t_fail_h:.2f} h ({cyc_str}) - "
                        f"Mode: {format_failure_mode_label(raw_fail_mode)}"
                    )
            diag_banner_html = f'<div class="plot-diag-banner">⚠️ {esc(diag_text)}</div>'

        if has_failure:
            toolbar_buttons_html = (
                f'<button type="button" class="plot-range-btn active" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {t_window_max}], false)\">0 to Failure (Auto)</button>\n"
                f'                <button type="button" class="plot-range-btn" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {max_t_js}], true)\">Full Test</button>\n"
                f'                <button type="button" class="plot-range-btn" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {init_24h_max}], false)\">Initial 24h</button>"
            )
        else:
            toolbar_buttons_html = (
                f'<button type="button" class="plot-range-btn active" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {max_t_js}], true)\">Full Test (Auto)</button>\n"
                f'                <button type="button" class="plot-range-btn" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {init_24h_max}], false)\">Initial 24h</button>"
            )

        toolbar_html = f"""
        <div class="plot-toolbar-wrapper">
            <div class="plot-toolbar" role="group" aria-label="Time Range Selector">
                {toolbar_buttons_html}
            </div>
            {diag_banner_html}
        </div>
        """

        fig_v, fig_cyc = create_symmetric_figures(
            report,
            view_mode="stable" if has_failure else "full",
            voltage_trace_name="Voltage (V)",
            include_empty_cycle_fig=True,
        )
        plots: List[Dict[str, Any]] = [
            figure_to_dashboard_spec("plot_vt", fig_v, toolbar_html=toolbar_html),
        ]
        if fig_cyc is not None:
            plots.append(figure_to_dashboard_spec("plot_overpot", fig_cyc))

        act_h = resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
        act_cyc = resolve_active_symmetric_metric(symm, "active_cycles", "total_cycles")
        act_op = resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
        act_hyst = resolve_active_symmetric_metric(symm, "mean_hysteresis_mv", "mean_hysteresis_mv")
        tot_h = symm.total_lifespan_hours if symm is not None else None
        tot_cyc = symm.total_cycles if symm is not None else None
        area_val = report.geometry.area_cm2 if report.geometry is not None else None

        summary_html = f"""
        <div class="metrics-card">
            <h3>Diagnostic Performance Summary</h3>
            <p><strong>Cell Status:</strong> {status_badge}</p>
            <p><strong>Active Cycling Lifespan:</strong> {esc(fmt_num(act_h, '.2f', ' h'))} ({esc(fmt_int(act_cyc))} active cycles)</p>
            <p><strong>Total Test Duration:</strong> {esc(fmt_num(tot_h, '.2f', ' h'))} ({esc(fmt_int(tot_cyc))} total cycles)</p>
            <p><strong>Mean Overpotential (η):</strong> {esc(fmt_num(act_op, '.2f', ' mV'))}</p>
            <p><strong>Mean Hysteresis (ΔV):</strong> {esc(fmt_num(act_hyst, '.2f', ' mV'))}</p>
            <p><strong>Active Area:</strong> {esc(fmt_num(area_val, '.3f', ' cm²'))}</p>
        </div>
        """
        return self._generate_html_container(report, summary_html, plots)

    def _render_asymmetric_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        asymm = report.asymmetric_cell
        fig_v, fig_ce, fig_nuc = create_asymmetric_figures(
            report,
            voltage_trace_name="Voltage (V)",
            include_empty_cycle_figs=True,
        )
        plots: List[Dict[str, Any]] = []
        if fig_ce is not None:
            plots.append(figure_to_dashboard_spec("plot_ce", fig_ce))
        if fig_nuc is not None:
            plots.append(figure_to_dashboard_spec("plot_nuc", fig_nuc))
        plots.append(figure_to_dashboard_spec("plot_vt", fig_v))

        warn_html = ""
        if asymm and asymm.warnings:
            warn_html = f'<p style="color:#c92a2a;"><strong>Warnings:</strong> {esc("; ".join(asymm.warnings))}</p>'

        summary_html = f"""
        <div class="metrics-card">
            <h3>Asymmetric Plating/Stripping Metrics</h3>
            <p><strong>Average CE:</strong> {esc(fmt_num(asymm.average_ce_percent if asymm else None, '.2f', '%'))}</p>
            <p><strong>Final CE:</strong> {esc(fmt_num(asymm.final_ce_percent if asymm else None, '.2f', '%'))}</p>
            <p><strong>Mean Nucleation Overpotential:</strong> {esc(fmt_num(asymm.mean_nucleation_overpotential_mv if asymm else None, '.2f', ' mV'))}</p>
            <p><strong>Cumulative Plating Capacity:</strong> {esc(fmt_num(asymm.cumulative_capacity_mah_cm2 if asymm else None, '.2f', ' mAh/cm²'))}</p>
            {warn_html}
        </div>
        """
        return self._generate_html_container(report, summary_html, plots)

    def _render_full_cell_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        fc = report.full_cell
        cap_unit = fc.capacity_unit if (fc and fc.capacity_unit) else "mAh/g"
        fig_cap, fig_v = create_full_cell_figures(report)

        plots: List[Dict[str, Any]] = [figure_to_dashboard_spec("plot_cap", fig_cap)]
        if fig_v is not None:
            plots.append(figure_to_dashboard_spec("plot_vt", fig_v))

        ee_val = resolve_full_cell_ee(fc)
        warn_html = ""
        if fc and fc.warnings:
            warn_html = f'<p style="color:#c92a2a;"><strong>Warnings:</strong> {esc("; ".join(fc.warnings))}</p>'

        summary_html = f"""
        <div class="metrics-card">
            <h3>Full Cell Performance Summary</h3>
            <p><strong>Initial Capacity:</strong> {esc(fmt_num(fc.initial_discharge_capacity_mah_g if fc else None, '.2f', f' {cap_unit}'))}</p>
            <p><strong>Final Capacity:</strong> {esc(fmt_num(fc.final_discharge_capacity_mah_g if fc else None, '.2f', f' {cap_unit}'))}</p>
            <p><strong>Capacity Retention:</strong> {esc(fmt_num(fc.capacity_retention_percent if fc else None, '.2f', '%'))}</p>
            <p><strong>Average CE:</strong> {esc(fmt_num(fc.average_coulombic_efficiency_percent if fc else None, '.2f', '%'))}</p>
            <p><strong>Average EE:</strong> {esc(fmt_num(ee_val, '.2f', '%'))}</p>
            {warn_html}
        </div>
        """
        return self._generate_html_container(report, summary_html, plots)

    def _render_lsv_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        lsv = report.lsv
        fig_lsv, fig_tafel = create_lsv_figures(
            report,
            lsv_title="Linear Sweep Voltammetry (LSV) Polarization Curve",
            tafel_title="Tafel Kinetics Plot (log₁₀ |j| vs Potential)",
        )
        plots = [
            figure_to_dashboard_spec("plot_lsv", fig_lsv),
            figure_to_dashboard_spec("plot_tafel", fig_tafel),
        ]

        her_str = fmt_num(lsv.her_onset_potential_v if lsv else None, ".4f", " V")
        her_thr_str = fmt_num(lsv.her_current_density_threshold_ma_cm2 if lsv else None, ".2f", " mA/cm²")
        her_line = f"{her_str} (at {her_thr_str})" if her_str != "N/A" else "N/A"

        summary_html = f"""
        <div class="metrics-card">
            <h3>HER Overpotential &amp; Corrosion Kinetics</h3>
            <p><strong>HER Onset Potential:</strong> {esc(her_line)}</p>
            <p><strong>Corrosion Potential (E_corr):</strong> {esc(fmt_num(lsv.corrosion_potential_ecorr_v if lsv else None, '.4f', ' V'))}</p>
            <p><strong>Corrosion Current (j_corr):</strong> {esc(fmt_num(lsv.corrosion_current_jcorr_ma_cm2 if lsv else None, '.5f', ' mA/cm²'))}</p>
            <p><strong>Cathodic Tafel Slope (β_c):</strong> {esc(fmt_num(lsv.tafel_slope_cathodic_mv_per_dec if lsv else None, '.2f', ' mV/dec'))}</p>
            <p><strong>Anodic Tafel Slope (β_a):</strong> {esc(fmt_num(lsv.tafel_slope_anodic_mv_per_dec if lsv else None, '.2f', ' mV/dec'))}</p>
            <p><strong>Electrochemical Stability Window:</strong> {esc(fmt_num(lsv.electrochemical_stability_window_v if lsv else None, '.3f', ' V'))}</p>
        </div>
        """
        return self._generate_html_container(report, summary_html, plots)

    def _render_eis_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        eis = report.eis
        fig_nyquist = create_eis_figure(report, title="Nyquist Impedance Spectrum")
        plots = [figure_to_dashboard_spec("plot_nyquist", fig_nyquist)]

        eq_circuit = eis.equivalent_circuit if (eis and eis.equivalent_circuit) else "R_s + R_ct // CPE"
        summary_html = f"""
        <div class="metrics-card">
            <h3>Impedance Spectroscopy Equivalent Circuit</h3>
            <p><strong>Equivalent Circuit:</strong> {esc(eq_circuit)}</p>
            <p><strong>Solution Resistance (R_s):</strong> {esc(fmt_num(eis.solution_resistance_rs_ohm if eis else None, '.3f', ' Ω'))}</p>
            <p><strong>Charge-Transfer Resistance (R_ct):</strong> {esc(fmt_num(eis.charge_transfer_resistance_rct_ohm if eis else None, '.3f', ' Ω'))}</p>
            <p><strong>Characteristic Frequency:</strong> {esc(fmt_num(eis.characteristic_frequency_hz if eis else None, '.2f', ' Hz'))}</p>
        </div>
        """
        return self._generate_html_container(report, summary_html, plots)

    def _render_cv_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        cv = report.cv
        fig_cv = create_cv_figure(report, title="Zinc Cyclic Voltammetry (CV) Curve", trace_color="#ff7f0e")
        plots = [figure_to_dashboard_spec("plot_cv", fig_cv)]

        epa_str = fmt_num(cv.anodic_peak_potential_epa_v if cv else None, ".4f", " V")
        ipa_str = fmt_num(cv.anodic_peak_current_ipa_ma if cv else None, ".3f", " mA")
        anodic_disp = f"{epa_str} ({ipa_str})" if epa_str != "N/A" else "N/A"

        epc_str = fmt_num(cv.cathodic_peak_potential_epc_v if cv else None, ".4f", " V")
        ipc_str = fmt_num(cv.cathodic_peak_current_ipc_ma if cv else None, ".3f", " mA")
        cathodic_disp = f"{epc_str} ({ipc_str})" if epc_str != "N/A" else "N/A"

        summary_html = f"""
        <div class="metrics-card">
            <h3>Cyclic Voltammetry Reversibility Metrics</h3>
            <p><strong>Anodic Peak (E_pa):</strong> {esc(anodic_disp)}</p>
            <p><strong>Cathodic Peak (E_pc):</strong> {esc(cathodic_disp)}</p>
            <p><strong>Peak Separation (ΔE_p):</strong> {esc(fmt_num(cv.peak_separation_delta_ep_mv if cv else None, '.2f', ' mV'))}</p>
            <p><strong>Current Ratio (I_pa / |I_pc|):</strong> {esc(fmt_num(cv.current_ratio_ipa_ipc if cv else None, '.3f'))}</p>
            <p><strong>Plating Onset Potential:</strong> {esc(fmt_num(cv.plating_onset_potential_v if cv else None, '.4f', ' V'))}</p>
        </div>
        """
        return self._generate_html_container(report, summary_html, plots)

    def _render_generic_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        fig_v, _ = create_generic_figures(report, voltage_trace_name="Voltage (V)")
        plots = [figure_to_dashboard_spec("plot_gen", fig_v)]
        return self._generate_html_container(report, "", plots)

    def _generate_html_container(
        self,
        report: ElectrochemicalAnalysisReport,
        summary_card_html: str,
        plots: List[Dict[str, Any]],
    ) -> str:
        return render_dashboard_html(report, summary_card_html, plots)

    # Static figure-factory aliases preserving 100% class-level API parity
    create_cv_figure = staticmethod(create_cv_figure)
    create_lsv_figures = staticmethod(create_lsv_figures)
    create_eis_figure = staticmethod(create_eis_figure)
    create_dqdv_figure = staticmethod(create_dqdv_figure)
    create_bo_surface_figure = staticmethod(create_bo_surface_figure)
    create_bo_convergence_figure = staticmethod(create_bo_convergence_figure)
    create_symmetric_figures = staticmethod(create_symmetric_figures)
    create_asymmetric_figures = staticmethod(create_asymmetric_figures)
    create_full_cell_figures = staticmethod(create_full_cell_figures)
    create_generic_figures = staticmethod(create_generic_figures)
    create_doe_design_figure = staticmethod(create_doe_design_figure)
    create_ot2_heatmap_figure = staticmethod(create_ot2_heatmap_figure)
    create_pareto_figure = staticmethod(create_pareto_figure)


__all__ = ["ElectrochemicalPlotEngine"]
