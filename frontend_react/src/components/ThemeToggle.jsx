import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Sun, Moon, SunMedium, Check } from "lucide-react";

const THEME_OPTIONS = [
  {
    id: "light",
    label: "Light",
    desc: "Botanical day view",
    icon: Sun,
  },
  {
    id: "dark",
    label: "Dark",
    desc: "Obsidian night view",
    icon: Moon,
  },
  {
    id: "outdoor",
    label: "Outdoor",
    desc: "High-contrast sunlight",
    icon: SunMedium,
  },
];

export default function ThemeToggle({ theme = "light", onChangeTheme, collapsed = false }) {
  const [open, setOpen] = useState(false);
  const btnRef = useRef(null);
  const menuRef = useRef(null);

  const current = THEME_OPTIONS.find((opt) => opt.id === theme) || THEME_OPTIONS[0];
  const ActiveIcon = current.icon;

  useEffect(() => {
    if (!open) return;
    const onOutside = (e) => {
      if (
        menuRef.current &&
        !menuRef.current.contains(e.target) &&
        btnRef.current &&
        !btnRef.current.contains(e.target)
      ) {
        setOpen(false);
      }
    };
    const onKey = (e) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onOutside);
    window.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onOutside);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  useEffect(() => {
    if (collapsed && open) setOpen(false);
  }, [collapsed, open]);

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        onClick={() => setOpen((v) => !v)}
        tabIndex={collapsed ? -1 : undefined}
        aria-label={`Display mode: ${current.label}. Tap to switch.`}
        aria-expanded={open}
        title={`Display mode: ${current.label} (Light / Dark / Outdoor)`}
        className={`flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-full border transition ${
          theme === "dark"
            ? "border-[#8EB69B]/40 bg-[#12443C] text-[#F8E347] hover:bg-[#19574C]"
            : theme === "outdoor"
            ? "border-[#051F20] bg-[#051F20] text-[#F8E347] hover:bg-[#105243]"
            : "border-[#DCE6DF]/90 bg-white/85 text-[#105243] hover:border-[#8EB69B] hover:bg-white hover:text-[#051F20]"
        }`}
      >
        <ActiveIcon className="h-3.5 w-3.5" />
      </button>

      {/* Fixed outside <header> so collapse overflow-hidden never clips the menu */}
      <AnimatePresence>
        {open && (
          <motion.div
            ref={menuRef}
            initial={{ opacity: 0, y: -8, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.97 }}
            transition={{ duration: 0.16, ease: "easeOut" }}
            role="menu"
            aria-label="Choose display mode"
            className="miasma-glass fixed right-3 top-[calc(env(safe-area-inset-top)+3.6rem)] z-[1002] w-56 rounded-2xl p-1.5 text-xs sm:right-5"
          >
            <div className="px-2.5 py-1.5 text-[10px] font-bold uppercase tracking-wider text-[#163832]/65">
              Display Mode
            </div>
            <div className="space-y-0.5">
              {THEME_OPTIONS.map(({ id, label, desc, icon: Icon }) => {
                const selected = theme === id;
                return (
                  <button
                    key={id}
                    type="button"
                    role="menuitemradio"
                    aria-checked={selected}
                    onClick={() => {
                      onChangeTheme(id);
                      setOpen(false);
                    }}
                    className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-left transition ${
                      selected
                        ? "bg-[#051F20] text-[#FAF7EE]"
                        : "text-[#051F20] hover:bg-[#DAF1DE]/60"
                    }`}
                  >
                    <span className="flex items-center gap-2.5">
                      <Icon className={`h-4 w-4 shrink-0 ${selected ? "text-[#F8E347]" : "text-[#105243]"}`} />
                      <span>
                        <span className="block text-xs font-bold leading-tight">{label}</span>
                        <span
                          className={`block text-[10.5px] leading-tight ${
                            selected ? "text-[#DAF1DE]/80" : "text-[#163832]/65"
                          }`}
                        >
                          {desc}
                        </span>
                      </span>
                    </span>
                    {selected && <Check className="h-3.5 w-3.5 shrink-0 text-[#F8E347]" />}
                  </button>
                );
              })}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
