// A labelled index slider with a number field (arrow keys work on the focused slider).

/** A labelled slider with a number field (arrow keys work on the focused slider). */
export function IndexSlider(props: {
  label: string;
  value: number;
  max: number;
  note?: string;
  title?: string;
  onChange: (value: number) => void;
}) {
  const { label, value, max, note, onChange } = props;
  const set = (v: number) => onChange(Math.min(max, Math.max(0, Math.round(v))));
  return (
    <label className="slider-row" title={props.title}>
      <span className="slider-axis">{label}</span>
      <input type="range" min={0} max={max} value={value} onChange={(e) => set(Number(e.target.value))} />
      <input
        type="number"
        className="slider-number"
        min={0}
        max={max}
        value={value}
        onChange={(e) => e.target.value !== "" && set(Number(e.target.value))}
      />
      <span className="slider-total">
        / {max}
        {note ? ` · ${note}` : ""}
      </span>
    </label>
  );
}
