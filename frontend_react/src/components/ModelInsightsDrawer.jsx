import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { X, Award, CheckCircle2 } from "lucide-react";

export default function ModelInsightsDrawer({ open, onClose, stationsData }) {
  const [ensembleView, setEnsembleView] = useState("india");
  const benchmark = stationsData?.worli_paper_benchmark || [];
  const indiaMeta = stationsData?.model_meta || {};
  const globalMeta = stationsData?.global_model_meta || null;

  const activeMeta = ensembleView === "global" && globalMeta ? globalMeta : indiaMeta;
  const models = activeMeta?.models || {};

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 z-[1100] bg-[#051F20]/50 backdrop-blur-xs"
          />
          <motion.aside
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", damping: 30, stiffness: 300 }}
            className="fixed right-0 top-0 z-[1110] h-full w-full max-w-2xl overflow-y-auto border-l border-[#DCE6DF] bg-[#FAFBF9] p-6 shadow-2xl"
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <h2 className="flex items-center gap-2 font-display text-xl font-extrabold text-[#051F20]">
                  <Award className="h-5 w-5 text-[#105243]" />
                  Model Selection &amp; Benchmark Evidence
                </h2>
                <p className="mt-1 text-xs text-[#163832]/75">
                  Why Miasma runs <strong className="text-[#105243]">XGBoost (delta)</strong> instead of{" "}
                  <code className="rounded bg-[#EAF1EC] px-1.5 py-0.5 text-[#051F20]">STL-CNN-BiLSTM-AM</code> in production.
                </p>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close Model Insights"
                className="cursor-pointer rounded-full border border-[#DCE6DF] bg-white p-2 text-[#163832] transition hover:bg-[#DAF1DE] hover:text-[#051F20]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Ensemble Switcher when Global 122-zone meta is available */}
            {globalMeta && (
              <div className="mt-4 flex w-fit rounded-full border border-[#DCE6DF] bg-[#EAF1EC] p-0.5 text-xs font-semibold">
                {[
                  { id: "india", label: "India-12 Specialist (35)" },
                  { id: "global", label: `Global ${globalMeta.zone_count || 122}-Zone (35)` },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setEnsembleView(opt.id)}
                    className={`cursor-pointer rounded-full px-3 py-1 transition ${
                      ensembleView === opt.id
                        ? "bg-[#051F20] text-[#F8E347] shadow-xs"
                        : "text-[#163832]/75 hover:text-[#051F20]"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            )}

            {/* Production Model Metadata */}
            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
              <MetaBox label="Architecture" value={activeMeta.architecture || "XGBoost-Direct-Delta"} />
              <MetaBox label="Beats Naive (35 models)" value={activeMeta.wins_vs_naive || "—"} />
              <MetaBox
                label="Training Window"
                value={activeMeta.date_range ? `${activeMeta.date_range.start} → ${activeMeta.date_range.end}` : "—"}
              />
            </div>

            {/* Worli Fair 2x2 Benchmark Table */}
            <div className="mt-6">
              <h3 className="font-display text-sm font-extrabold text-[#051F20]">
                Worli CPCB Fair 2×2 Showdown (Untouched 2025 Test)
              </h3>
              <p className="mt-0.5 text-[11px] text-[#163832]/65">
                Loaded from <code className="rounded bg-[#EAF1EC] px-1 py-0.5">benchmarks/plots/fair_2x2_showdown.csv</code>.
              </p>
              <div className="mt-3 overflow-x-auto rounded-2xl border border-[#DCE6DF] bg-white">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#F2F6F3] text-[10px] font-bold uppercase tracking-wider text-[#163832]/65">
                    <tr>
                      <th className="px-3 py-2.5">Model</th>
                      <th className="px-2 py-2.5 text-right">2024 Val</th>
                      <th className="px-2 py-2.5 text-right">2025 RMSE</th>
                      <th className="px-2 py-2.5 text-right">2025 R²</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EAF1EC] text-[#163832]">
                    {benchmark.map((row, i) => {
                      const highlight = row.model.includes("XGBoost (delta");
                      return (
                        <tr key={i} className={highlight ? "bg-[#DAF1DE]/65 font-semibold text-[#105243]" : ""}>
                          <td className="px-3 py-2">{row.model}</td>
                          <td className="tabular-nums px-2 py-2 text-right">{row.val_2024_rmse?.toFixed(2) ?? "—"}</td>
                          <td className="tabular-nums px-2 py-2 text-right font-bold">{row.test_all_rmse?.toFixed(2) ?? "—"}</td>
                          <td className="tabular-nums px-2 py-2 text-right">{row.test_all_r2?.toFixed(3) ?? "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Holdout Metrics */}
            <div className="mt-6">
              <h3 className="font-display text-sm font-extrabold text-[#051F20]">
                {ensembleView === "global"
                  ? "Global 122-Zone XGBoost Holdout Metrics (t+1 & t+7)"
                  : "India 12-City Specialist Holdout Metrics (t+1 & t+7)"}
              </h3>
              <div className="mt-3 grid gap-2.5 sm:grid-cols-2">
                {Object.entries(models).map(([p, horizons]) => {
                  const h1 = horizons?.["1"];
                  const h7 = horizons?.["7"];
                  return (
                    <div key={p} className="rounded-2xl border border-[#DCE6DF] bg-white p-3.5 text-xs">
                      <div className="flex items-center justify-between font-bold uppercase text-[#105243]">
                        <span>{p.replace("_", ".")}</span>
                        {(h1?.beats_naive || h7?.beats_naive) && (
                          <CheckCircle2 className="h-3.5 w-3.5 text-[#105243]" />
                        )}
                      </div>
                      <div className="mt-1.5 space-y-1 text-[11px] text-[#163832]/80">
                        <div className="tabular-nums">
                          t+1: RMSE <strong className="text-[#051F20]">{h1?.metrics?.rmse?.toFixed(2)}</strong> vs Naive{" "}
                          {h1?.naive_persistence?.rmse?.toFixed(2)} (R² {h1?.metrics?.r2?.toFixed(2)})
                        </div>
                        <div className="tabular-nums">
                          t+7: RMSE <strong className="text-[#051F20]">{h7?.metrics?.rmse?.toFixed(2)}</strong> vs Naive{" "}
                          {h7?.naive_persistence?.rmse?.toFixed(2)} (R² {h7?.metrics?.r2?.toFixed(2)})
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}

function MetaBox({ label, value }) {
  return (
    <div className="rounded-2xl border border-[#DCE6DF] bg-white p-3">
      <div className="text-[10px] font-bold uppercase tracking-wider text-[#163832]/55">{label}</div>
      <div className="mt-1 text-xs font-extrabold text-[#051F20]">{value}</div>
    </div>
  );
}
