import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'SmartVet — Doctor VQA Review Portal',
  description: 'Clinical verification interface for LSD and FMD cattle Visual Question Answering dataset',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning className="h-full antialiased">
      <body className="min-h-full flex flex-col font-sans selection:bg-[#D97757]/30 selection:text-[#1A1918] dark:selection:text-[#ECEAE4]">
        {children}
      </body>
    </html>
  );
}
