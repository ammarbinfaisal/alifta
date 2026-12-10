// Geometric ornament, used only at structural moments: the title cartouche,
// volume headpieces, the Basmala and section breaks. All decorative (aria-hidden).

/** Eight-pointed star: two interlaced squares with an inner rosette. */
export function Star({ size = 18, className = "" }: { size?: number; className?: string }) {
  return (
    <svg className={`star ${className}`} width={size} height={size} viewBox="-50 -50 100 100" aria-hidden="true">
      <g fill="none" stroke="currentColor" strokeWidth="5" strokeLinejoin="miter">
        <rect x="-32" y="-32" width="64" height="64" />
        <rect x="-32" y="-32" width="64" height="64" transform="rotate(45)" />
        <circle r="13" />
      </g>
      <circle r="5" fill="currentColor" />
    </svg>
  );
}

/** Hairline — star — hairline. */
export function Divider({ className = "" }: { className?: string }) {
  return (
    <div className={`divider ${className}`} aria-hidden="true">
      <span />
      <Star size={16} />
      <span />
    </div>
  );
}

/** A band of interlaced stars, for the head of the home page and volume pages. */
export function Band({ id = "band" }: { id?: string }) {
  return (
    <svg className="band" width="100%" height="28" aria-hidden="true">
      <defs>
        <pattern id={id} width="28" height="28" patternUnits="userSpaceOnUse">
          <g transform="translate(14 14)" fill="none" stroke="currentColor" strokeWidth="1">
            <rect x="-8" y="-8" width="16" height="16" />
            <rect x="-8" y="-8" width="16" height="16" transform="rotate(45)" />
            <path d="M-14 0H-11.3M11.3 0H14" />
          </g>
        </pattern>
      </defs>
      <rect width="100%" height="28" fill={`url(#${id})`} />
    </svg>
  );
}
