import type { Metadata, Viewport } from "next";
import Link from "next/link";
import Script from "next/script";
import { Amiri, Cormorant_Garamond, Source_Serif_4 } from "next/font/google";
import { Star } from "@/components/ornament";
import { ThemeToggle, themeScript } from "@/components/theme-toggle";
import { SITE_DESCRIPTION, SITE_NAME, SITE_URL, ldJson, websiteLd } from "@/lib/site";
import "./globals.css";

// Display: Cormorant Garamond — classical, high-contrast, for titles and numerals only.
const display = Cormorant_Garamond({ subsets: ["latin", "latin-ext"], weight: ["500", "600", "700"], style: ["normal", "italic"], variable: "--font-display" });
// Text: Source Serif 4 — optical sizes, sturdy at 18–20px for long reading.
const text = Source_Serif_4({ subsets: ["latin", "latin-ext"], axes: ["opsz"], style: ["normal", "italic"], variable: "--font-text" });
// Arabic: Amiri — classical naskh in the Bulaq tradition.
const arabic = Amiri({ subsets: ["arabic"], weight: ["400", "700"], variable: "--font-arabic" });

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: { default: `${SITE_NAME} — fatwas in English`, template: `%s · ${SITE_NAME}` },
  description: SITE_DESCRIPTION,
  applicationName: SITE_NAME,
  authors: [{ name: "Shaykh ‘Abdul-‘Aziz ibn ‘Abdullah ibn Baz" }],
  keywords: ["Ibn Baz", "fatwa", "fatawa", "Majmoo al-Fatawa", "Islamic rulings", "fiqh", "English fatwas", "Salah", "Zakah", "Hajj", "Sawm"],
  openGraph: { type: "website", siteName: SITE_NAME, locale: "en_US", url: "/", title: SITE_NAME, description: SITE_DESCRIPTION },
  twitter: { card: "summary_large_image", title: SITE_NAME, description: SITE_DESCRIPTION },
  robots: { index: true, follow: true, googleBot: { index: true, follow: true, "max-snippet": -1, "max-image-preview": "large" } },
  formatDetection: { telephone: false },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f6efe0" },
    { media: "(prefers-color-scheme: dark)", color: "#17130f" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${display.variable} ${text.variable} ${arabic.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
        <script type="application/ld+json" dangerouslySetInnerHTML={ldJson(websiteLd())} />
        <Script async src="https://www.googletagmanager.com/gtm.js?id=GTM-PGMNVXHR" />
        <Script id="gtm-init" dangerouslySetInnerHTML={{ __html: `
          window.dataLayer = window.dataLayer || [];
          function gtag(){dataLayer.push(arguments);}
          gtag('js', new Date());
        ` }} />
      </head>
      <body>
        <a href="#main" className="skip">
          Skip to content
        </a>
        <header className="site-header">
          <Link href="/" className="wordmark">
            <Star size={16} />
            <span>
              Majmoo‘ al-Fatawa <span className="wordmark-sub">of Ibn Baz</span>
            </span>
          </Link>
          <nav aria-label="Site">
            <Link href="/search/" className="icon-btn" aria-label="Search">
              <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6">
                <circle cx="10.5" cy="10.5" r="6.5" />
                <path d="m15.5 15.5 5 5" />
              </svg>
            </Link>
            <ThemeToggle />
          </nav>
        </header>
        <main id="main">{children}</main>
        <footer className="site-footer">
          <Star size={14} />
          <p>
            English translation of <i>Majmoo‘ Fatawa wa Maqalat Mutanawwi‘ah</i> by Shaykh ‘Abdul-‘Aziz ibn ‘Abdullah ibn Baz
            (d. 1420 AH). Page numbers in the margin follow the printed English volumes.
          </p>
        </footer>
      </body>
    </html>
  );
}
