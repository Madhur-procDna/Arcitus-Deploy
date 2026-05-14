'use client';
import React, { createContext, useContext, useState, useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { clearClientChatSession } from '@/utils/clearChatSession';

interface User {
  username: string;
}

interface AuthContextType {
  user: User | null;
  login: (username: string, password: string) => Promise<boolean>;
  logout: () => Promise<void>;
  isAuthenticated: boolean;
  isLoading: boolean;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);
const LOCAL_AUTH_USER_KEY = 'sda_auth_user';

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const router = useRouter();

  useEffect(() => {
    const hydrateSession = () => {
      const localUser = sessionStorage.getItem(LOCAL_AUTH_USER_KEY);
      if (localUser) {
        setUser({ username: localUser });
        setIsAuthenticated(true);
      } else {
        setUser(null);
        setIsAuthenticated(false);
      }
      setIsLoading(false);
    };
    hydrateSession();
  }, []);

  const login = async (username: string, password: string): Promise<boolean> => {
    // Hardcoded auth as requested to eliminate server-side delay
    if (username === 'admin' && password === 'admin123') {
      const safeUser = username.trim() || 'admin';
      setUser({ username: safeUser });
      setIsAuthenticated(true);
      sessionStorage.setItem(LOCAL_AUTH_USER_KEY, safeUser);
      
      const redirectPath = sessionStorage.getItem('redirectAfterLogin');
      if (redirectPath && !redirectPath.startsWith('/login')) {
        sessionStorage.removeItem('redirectAfterLogin');
        router.push(redirectPath);
      } else {
        sessionStorage.removeItem('redirectAfterLogin');
        router.push('/');
      }
      return true;
    }
    
    setUser(null);
    setIsAuthenticated(false);
    return false;
  };

  const logout = async () => {
    setUser(null);
    setIsAuthenticated(false);
    sessionStorage.removeItem(LOCAL_AUTH_USER_KEY);
    clearClientChatSession();
    router.push('/login');
  };

  return (
    <AuthContext.Provider value={{ user, login, logout, isAuthenticated, isLoading }}>
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};
