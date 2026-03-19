import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VPS Deploy Sandbox",
};


interface RootLayoutProps {
  children: React.ReactNode;
}

export default function RootLayout({ children }: Readonly<RootLayoutProps>) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased">
        <div aria-hidden="true" className="fluid-background">
          <span className="fluid-orb fluid-orb-1" />
          <span className="fluid-orb fluid-orb-2" />
          <span className="fluid-orb fluid-orb-3" />
        </div>
        <div className="app-root">{children}</div>
      </body>
    </html>
  );
}
