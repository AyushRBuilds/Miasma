import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Download, Share, X } from "lucide-react";

function isRunningStandalone() {
  if (typeof window === "undefined") return false;
  return (
    window.matchMedia?.("(display-mode: standalone)").matches ||
    window.navigator.standalone === true
  );
}

function isIosSafari() {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  const isIos = /iphone|ipad|ipod/i.test(ua);
  const isWebKit = /safari/i.test(ua) && !/crios|fxios|edgios|opios/i.test(ua);
  return isIos && isWebKit;
}

export default function InstallAppButton({ collapsed = false }) {
  const [standalone, setStandalone] = useState(isRunningStandalone);
  const [deferredPrompt, setDeferredPrompt] = useState(null);
  const [iosEligible, setIosEligible] = useState(false);
  const [iosTipOpen, setIosTipOpen] = useState(false);
  const tipRef = useRef(null);
  const buttonRef = useRef(null);

  useEffect(() => {
    if (standalone) return;
    setIosEligible(isIosSafari());

    const mq = window.matchMedia?.("(display-mode: standalone)");
    const onDisplayChange = (e) => {
      if (e.matches) {
        setStandalone(true);
        setDeferredPrompt(null);
        setIosTipOpen(false);
      }
    };
    mq?.addEventListener?.("change", onDisplayChange);

    const onBeforeInstallPrompt = (e) => {
      e.preventDefault();
      setDeferredPrompt(e);
    };
    const onAppInstalled = () => {
      setStandalone(true);
      setDeferredPrompt(null);
      setIosTipOpen(false);
    };

    window.addEventListener("beforeinstallprompt", onBeforeInstallPrompt);
    window.addEventListener("appinstalled", onAppInstalled);

    return () => {
      mq?.removeEventListener?.("change", onDisplayChange);
      window.removeEventListener("beforeinstallprompt", onBeforeInstallPrompt);
      window.removeEventListener("appinstalled", onAppInstalled);
    };
  }, [standalone]);

  useEffect(() => {
    if (!iosTipOpen) return;
    const onOutside = (e) => {
      if (
        tipRef.current &&
        !tipRef.current.contains(e.target) &&
        buttonRef.current &&
        !buttonRef.current.contains(e.target)
      ) {
        setIosTipOpen(false);
      }
    };
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
  }, [iosTipOpen]);

  useEffect(() => {
    if (collapsed && iosTipOpen) setIosTipOpen(false);
  }, [collapsed, iosTipOpen]);

  if (standalone || (!deferredPrompt && !iosEligible)) return null;

  const handleClick = async () => {
    if (deferredPrompt) {
      try {
        deferredPrompt.prompt();
        const choice = await deferredPrompt.userChoice;
        if (choice?.outcome === "accepted") {
          setDeferredPrompt(null);
        }
      } catch {
        setDeferredPrompt(null);
      }
      return;
    }
    setIosTipOpen((v) => !v);
  };

  return (
    <>
      <button
        ref={buttonRef}
        type="button"
        onClick={handleClick}
        tabIndex={collapsed ? -1 : undefined}
        aria-label="Install Miasma app"
        aria-expanded={iosEligible && !deferredPrompt ? iosTipOpen : undefined}
        title={deferredPrompt ? "Install Miasma on your device" : "How to install Miasma on iPhone"}
        className="flex h-7 cursor-pointer items-center gap-1 rounded-full border border-[#8EB69B]/65 bg-[#051F20] px-2 text-[11px] font-semibold text-[#DAF1DE] shadow-xs transition hover:bg-[#105243] xl:px-2.5"
      >
        <Download className="h-3 w-3 shrink-0 text-[#F8E347]" />
        <span className="hidden whitespace-nowrap xl:inline">Install</span>
      </button>

      {/* Fixed outside <header> so collapse overflow-hidden never clips the iOS tip */}
      <AnimatePresence>
        {iosTipOpen && !deferredPrompt && (
          <motion.div
            ref={tipRef}
            initial={{ opacity: 0, y: -8, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.97 }}
            transition={{ duration: 0.18, ease: "easeOut" }}
            role="dialog"
            aria-label="Install Miasma on iPhone"
            className="fixed right-3 top-[calc(env(safe-area-inset-top)+3.6rem)] z-[1002] w-[268px] rounded-2xl border border-[#DCE6DF] bg-white/96 p-3 text-xs text-[#163832] shadow-[0_14px_34px_-12px_rgba(5,31,32,0.32)] backdrop-blur-xl sm:right-5"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="font-display text-[12px] font-extrabold text-[#051F20]">
                Install Miasma on iPhone
              </div>
              <button
                type="button"
                onClick={() => setIosTipOpen(false)}
                aria-label="Close install tip"
                className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded-full text-[#163832]/60 hover:bg-[#EAF1EC] hover:text-[#051F20]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
            <p className="mt-1.5 leading-relaxed text-[#163832]/85">
              Tap{" "}
              <span className="inline-flex items-center gap-0.5 rounded-md border border-[#DCE6DF] bg-[#F2F6F3] px-1.5 py-0.5 font-semibold text-[#051F20]">
                <Share className="h-3 w-3 text-[#105243]" />
                Share
              </span>{" "}
              in Safari&apos;s toolbar, then select{" "}
              <strong className="text-[#051F20]">Add to Home Screen</strong>.
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
