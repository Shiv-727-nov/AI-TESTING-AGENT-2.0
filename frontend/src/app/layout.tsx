"use client";

import '../index.css';
import { usePathname } from 'next/navigation';
import { ReactNode } from 'react';
import Sidebar from '../components/layout/Sidebar';
import Header from '../components/layout/Header';
import AuthProvider from '../components/auth/AuthProvider';

export default function RootLayout({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const isLanding = pathname === '/';

  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <title>AI Testing Agent</title>
      </head>
      <body suppressHydrationWarning>
        {isLanding ? (
          children
        ) : (
          <div className="app-shell">
            <Sidebar />
            <div className="app-main">
              <Header />
              <main className="app-content">
                <AuthProvider>{children}</AuthProvider>
              </main>
            </div>
          </div>
        )}
      </body>
    </html>
  );
}
