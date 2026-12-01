import { useEffect, useState, type ReactNode } from 'react';

/** Two-tap confirmation that works everywhere (embedded frames block confirm()). */
export default function ConfirmButton({ children, ask, onConfirm, className = 'danger' }: { children: ReactNode; ask: string; onConfirm: () => void; className?: string }) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = setTimeout(() => setArmed(false), 3000);
    return () => clearTimeout(t);
  }, [armed]);
  return (
    <button
      className={`${className} ${armed ? 'armed' : ''}`}
      onClick={() => {
        if (armed) {
          setArmed(false);
          onConfirm();
        } else setArmed(true);
      }}
    >
      {armed ? ask : children}
    </button>
  );
}
