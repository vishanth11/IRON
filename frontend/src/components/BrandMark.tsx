export function BrandMark({ className = 'h-8 w-8' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <rect x="2" y="2" width="36" height="36" rx="10" fill="#151D2C" stroke="rgba(120,107,255,0.45)" strokeWidth="1.5" />
      {/* Transformer dual coil symbol */}
      <circle cx="15" cy="20" r="6.5" stroke="#38BDF8" strokeWidth="2" />
      <circle cx="25" cy="20" r="6.5" stroke="#786BFF" strokeWidth="2" />
      {/* Magnetic core vertical flux bars */}
      <line x1="20" y1="9" x2="20" y2="31" stroke="#F4F6FC" strokeOpacity="0.6" strokeWidth="1.4" strokeDasharray="2 2" />
      {/* AI edge node pulse */}
      <circle cx="20" cy="20" r="2.2" fill="#2DD4A7" />
    </svg>
  );
}
