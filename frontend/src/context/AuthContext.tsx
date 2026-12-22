import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api, ApiError, getStoredToken, onUnauthorized, setStoredToken } from "../api/client";
import type { UserPublic } from "../types/api";

export interface TelemetrySnapshot {
  strategy: string;
  alpha_u: number;
  latency_ms: number;
  fallback_used: boolean;
}

interface AuthContextValue {
  user: UserPublic | null;
  loading: boolean;
  apiOffline: boolean;
  telemetry: TelemetrySnapshot | null;
  setTelemetry: (snap: TelemetrySnapshot | null) => void;
  login: (emailOrUsername: string, password: string) => Promise<UserPublic>;
  register: (email: string, username: string, password: string) => Promise<UserPublic>;
  logout: () => void;
  refreshUser: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<UserPublic | null>(null);
  const [loading, setLoading] = useState(true);
  const [apiOffline, setApiOffline] = useState(false);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);

  const logout = useCallback(() => {
    setStoredToken(null);
    setUser(null);
    setTelemetry(null);
  }, []);

  const refreshUser = useCallback(async () => {
    const token = getStoredToken();
    if (!token) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      const me = await api.me();
      setUser(me);
      setApiOffline(false);
    } catch (err) {
      if (err instanceof ApiError && err.isNetworkError) {
        setApiOffline(true);
      } else {
        setStoredToken(null);
        setUser(null);
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    onUnauthorized(() => {
      setUser(null);
      setTelemetry(null);
    });
    void refreshUser();
  }, [refreshUser]);

  const login = useCallback(async (emailOrUsername: string, password: string) => {
    const res = await api.login(emailOrUsername, password);
    setStoredToken(res.access_token);
    setUser(res.user);
    setApiOffline(false);
    return res.user;
  }, []);

  const register = useCallback(async (email: string, username: string, password: string) => {
    const res = await api.register(email, username, password);
    setStoredToken(res.access_token);
    setUser(res.user);
    setApiOffline(false);
    return res.user;
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        apiOffline,
        telemetry,
        setTelemetry,
        login,
        register,
        logout,
        refreshUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
