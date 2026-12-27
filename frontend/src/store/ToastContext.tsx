import React, { createContext, useCallback, useContext, useState } from 'react';
import { CheckCircle2, AlertTriangle, Info, X } from 'lucide-react';

export type ToastTone = 'success' | 'warning' | 'error' | 'info';

interface ToastMessage {
  id: string;
  tone: ToastTone;
  title: string;
  detail?: string;
}

interface ToastContextValue {
  pushToast: (tone: ToastTone, title: string, detail?: string) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [items, setItems] = useState<ToastMessage[]>([]);

  const pushToast = useCallback((tone: ToastTone, title: string, detail?: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setItems((prev) => [...prev.slice(-3), { id, tone, title, detail }]);
    setTimeout(() => {
      setItems((prev) => prev.filter((item) => item.id !== id));
    }, 4500);
  }, []);

  const dismiss = useCallback((id: string) => {
    setItems((prev) => prev.filter((item) => item.id !== id));
  }, []);

  return (
    <ToastContext.Provider value={{ pushToast }}>
      {children}
      <div
        aria-live="polite"
        className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm w-full pointer-events-none px-3 sm:px-0"
      >
        {items.map((item) => {
          const border =
            item.tone === 'success'
              ? 'border-[#2dd4a7]/40'
              : item.tone === 'warning'
                ? 'border-[#f5b84b]/40'
                : item.tone === 'error'
                  ? 'border-[#f06464]/50'
                  : 'border-[#38bdf8]/40';
          return (
            <div
              key={item.id}
              role="status"
              className={`pointer-events-auto flex items-start gap-3 rounded-xl border ${border} bg-[#151d2c]/95 backdrop-blur px-4 py-3 shadow-xl`}
            >
              {item.tone === 'success' && <CheckCircle2 className="h-4 w-4 text-[#2dd4a7] mt-0.5 shrink-0" />}
              {(item.tone === 'warning' || item.tone === 'error') && (
                <AlertTriangle
                  className={`h-4 w-4 mt-0.5 shrink-0 ${
                    item.tone === 'error' ? 'text-[#f06464]' : 'text-[#f5b84b]'
                  }`}
                />
              )}
              {item.tone === 'info' && <Info className="h-4 w-4 text-[#38bdf8] mt-0.5 shrink-0" />}
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-[#f4f6fc]">{item.title}</p>
                {item.detail && <p className="text-xs text-[#a1abc0] mt-0.5 break-words">{item.detail}</p>}
              </div>
              <button
                type="button"
                aria-label="Dismiss notification"
                onClick={() => dismiss(item.id)}
                className="text-[#a1abc0] hover:text-[#f4f6fc] p-0.5"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) return { pushToast: () => {} };
  return ctx;
}
