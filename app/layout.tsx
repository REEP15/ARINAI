import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ARIN.AI — AI Digital Representation",
  description:
    "An AI digital representation of Arin Rohatgi. Explore his background and work through text and voice.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
