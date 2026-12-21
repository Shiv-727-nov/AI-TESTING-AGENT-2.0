import '../index.css';
import Sidebar from '../components/layout/Sidebar';
import Header from '../components/layout/Header';
import AuthProvider from '../components/auth/AuthProvider';
import { ReactNode } from 'react';

export const metadata = {
  title: 'AI Testing Agent',
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="app-shell">
          <Sidebar />
          <div className="app-main">
            <Header />
            <main className="app-content">
              <AuthProvider>{children}</AuthProvider>
            </main>
          </div>
        </div>
      </body>
    </html>
  );
}
