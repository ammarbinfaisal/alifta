import { ImageResponse } from "next/og";

// One prerendered share card for the whole site (pages inherit it).
export const dynamic = "force-static";
export const alt = "Majmoo‘ al-Fatawa of Ibn Baz — the collected fatwas in English";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

function Star({ s = 40 }: { s?: number }) {
  return (
    <svg width={s} height={s} viewBox="-50 -50 100 100">
      <g fill="none" stroke="#9a7224" strokeWidth="5">
        <rect x="-32" y="-32" width="64" height="64" />
        <rect x="-32" y="-32" width="64" height="64" transform="rotate(45)" />
        <circle r="13" />
      </g>
      <circle r="5" fill="#9a7224" />
    </svg>
  );
}

export default function OgImage() {
  const row = Array.from({ length: 24 }, (_, i) => <Star key={i} s={30} />);
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          alignItems: "center",
          background: "#f6efe0",
          color: "#2b2118",
          padding: "36px 0",
          fontFamily: "serif",
        }}
      >
        <div style={{ display: "flex", gap: 18, opacity: 0.6 }}>{row}</div>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 18 }}>
          <Star s={56} />
          <div style={{ fontSize: 92, fontWeight: 600, letterSpacing: -1 }}>Majmoo‘ al-Fatawa</div>
          <div style={{ fontSize: 36, fontStyle: "italic", color: "#62513f" }}>
            The collected fatwas of Shaykh ‘Abdul-‘Aziz ibn Baz, in English
          </div>
        </div>
        <div style={{ display: "flex", gap: 18, opacity: 0.6 }}>{row}</div>
      </div>
    ),
    size,
  );
}
