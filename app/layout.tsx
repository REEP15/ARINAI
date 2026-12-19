import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ARIN.AI — AI Digital Representation",
  description:
    "Speak with ARIN.AI, an AI digital representation of Arin Rohatgi.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
