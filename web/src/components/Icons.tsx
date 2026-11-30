// The few UI icons, as inline SVG (no icon library). 16x16, 1.5px strokes,
// currentColor. Always decorative: the button around an icon carries the label.

type Name = "menu" | "settings" | "close" | "plus" | "edit" | "trash" | "check";

const PATHS: Record<Name, string> = {
  menu: "M2.5 4h11M2.5 8h11M2.5 12h11",
  settings: "M2.5 4.5h6M11.5 4.5h2M2.5 11.5h2M7.5 11.5h6M8.5 3v3M7.5 10v3",
  close: "M4 4l8 8M12 4l-8 8",
  plus: "M8 3v10M3 8h10",
  edit: "M10.5 3.5l2 2L6 12H4v-2z",
  trash: "M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5",
  check: "M3.5 8.5l3 3 6-7",
};

export function Icon({ name }: { name: Name }) {
  return (
    <svg className="icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"
         strokeLinecap="square" strokeLinejoin="miter" aria-hidden="true" focusable="false">
      <path d={PATHS[name]} />
    </svg>
  );
}
