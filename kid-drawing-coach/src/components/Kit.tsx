import { useEffect, useRef, type ButtonHTMLAttributes, type ReactNode } from 'react';

const icons = {
  trace: <><path d="M3 17c3-9 6 3 10-5s6-7 8-6"/><circle cx="3" cy="17" r="1.5"/><circle cx="21" cy="6" r="1.5"/></>,
  home: <><path d="m3 10 9-7 9 7v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><path d="M9 21v-7h6v7"/></>,
  chart: <><path d="M3 3v18h18M8 16v-4m5 4V7m5 9v-7"/></>,
  lab: <><path d="M9 3h6m-5 0v7L4 19a1 1 0 0 0 1 2h14a1 1 0 0 0 1-2l-6-9V3M8 15h8"/><path d="M11 18h.01m3-1h.01"/></>,
  arrow: <path d="M4 12h15m-6-6 6 6-6 6"/>,
  back: <path d="M20 12H5m6 6-6-6 6-6"/>,
  star: <path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1 6.2-5.5-3-5.5 3 1-6.2L3 9.6l6.2-.9z"/>,
  trophy: <><path d="M8 21h8m-4-6v6M7 4h10v6a5 5 0 0 1-10 0zm0 2H3v2a4 4 0 0 0 4 4m10-6h4v2a4 4 0 0 1-4 4"/></>,
  pencil: <path d="m4 16-1 5 5-1L21 7l-4-4ZM14 6l4 4"/>,
  sound: <><path d="M11 4 6 8H3v8h3l5 4z"/><path d="M15 8a6 6 0 0 1 0 8m3-11a10 10 0 0 1 0 14"/></>,
  muted: <><path d="M11 4 6 8H3v8h3l5 4z"/><path d="m16 9 6 6m0-6-6 6"/></>,
  expand: <path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/>,
  undo: <path d="M9 6 4 11l5 5m-5-5h10a5 5 0 0 1 0 10"/>,
  clear: <path d="M4 7h16M9 7V4h6v3M7 7l1 13h8l1-13M10 11v5m4-5v5"/>,
  hint: <path d="M9 18h6m-5 3h4m-5-6c0-2-3-3-3-7a6 6 0 1 1 12 0c0 4-3 5-3 7z"/>,
  check: <path d="m4 12 5 5L20 6"/>,
  user: <><circle cx="12" cy="8" r="3"/><path d="M4 21v-2a4 4 0 0 1 4-4h8a4 4 0 0 1 4 4v2"/></>,
  close: <path d="m6 6 12 12m0-12L6 18"/>,
} satisfies Record<string, ReactNode>;

export function Icon({ name, size = 20 }: { name: keyof typeof icons; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">{icons[name]}</svg>;
}

export function Button({ tone = 'secondary', className = '', type = 'button', ...props }:
  ButtonHTMLAttributes<HTMLButtonElement> & { tone?: 'primary' | 'secondary' | 'quiet' }) {
  return <button {...props} type={type} className={`nt-button nt-${tone} ${className}`} />;
}

export function Card({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <section className={`nt-card ${className}`}>{children}</section>;
}

export function Progress({ label, value, max = 100 }: { label: string; value: number; max?: number }) {
  return <progress className="nt-progress" aria-label={label} value={Math.min(value, max)} max={max} />;
}

export function Metric({ label, value, detail }: { label: string; value: ReactNode; detail?: string }) {
  return <div className="nt-metric"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</div>;
}

export function Notice({ kind = 'empty', children }: { kind?: 'empty' | 'loading' | 'error'; children: ReactNode }) {
  return <div className={`nt-notice nt-notice-${kind}`} role={kind === 'error' ? 'alert' : kind === 'loading' ? 'status' : undefined}>
    {kind === 'loading' && <span className="nt-spinner" aria-hidden="true" />}{children}
  </div>;
}

export function Dialog({ title, children, onClose }: { title: string; children: ReactNode; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  return <dialog ref={ref} className="nt-dialog" aria-labelledby="nt-dialog-title" onClose={onClose}>
    <div className="nt-section-head"><h2 id="nt-dialog-title">{title}</h2>
      <Button tone="quiet" aria-label="Close profile" onClick={() => ref.current?.close()}><Icon name="close" /></Button></div>
    {children}
  </dialog>;
}
