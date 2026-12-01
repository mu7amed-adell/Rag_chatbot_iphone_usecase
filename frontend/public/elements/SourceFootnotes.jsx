// Numbered footnotes under an answer; each one expands to the full guide passage it cites.
export default function SourceFootnotes() {
  return (
    <div className="mt-1 flex flex-col gap-1 text-sm">
      {props.footnotes.map((f) => (
        <details key={f.number} className="group rounded-md border border-border/60 px-3 py-1.5">
          <summary className="cursor-pointer select-none list-none text-muted-foreground hover:text-foreground">
            <span className="mr-1 font-semibold text-foreground">[{f.number}]</span>
            {f.label}
            <span className="ml-2 text-xs opacity-60 group-open:hidden">show passage</span>
            <span className="ml-2 hidden text-xs opacity-60 group-open:inline">hide passage</span>
          </summary>
          <div className="mt-2 whitespace-pre-wrap leading-relaxed text-foreground/90">{f.text}</div>
        </details>
      ))}
    </div>
  );
}
