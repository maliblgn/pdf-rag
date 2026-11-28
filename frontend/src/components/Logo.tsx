// The app mark: a page with a filled citation dot, the same round marker the answers use for sources.
export default function Logo({ className = "size-8" }: { className?: string }) {
  return (
    <span className={`grid shrink-0 place-items-center rounded-[10px] bg-accent text-on-accent ${className}`} aria-hidden="true">
      <svg viewBox="0 0 24 24" fill="none" className="size-[70%]" focusable="false">
        <path
          d="M6.5 3.5h7l4 4v9.5M6.5 3.5v17h7.5"
          stroke="currentColor"
          strokeWidth="1.7"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path d="M13.5 3.5v4h4M9.5 11h5M9.5 14h3" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
        <circle cx="17.5" cy="19" r="3" fill="currentColor" />
      </svg>
    </span>
  );
}
