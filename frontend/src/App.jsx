import React, { useState } from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import AuthModal from './components/AuthModal';
import Navbar from './components/Navbar';
import Footer from './components/Footer';
import HomePage from './pages/HomePage';
import ScreeningPage from './pages/ScreeningPage';
import ResultsPage from './pages/ResultsPage';
import ScreeningsHistoryPage from './pages/ScreeningsHistoryPage';
import AboutPage from './pages/AboutPage';
import SystemPage from './pages/SystemPage';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import { saveActiveScreening, loadActiveScreening } from './utils/screeningSession';

export default function App() {
  const [screeningSession, setScreeningSession] = useState(() => loadActiveScreening());

  const handleScreeningSuccess = (result, inputPayload = null) => {
    const nextSession = {
      result,
      inputPayload: inputPayload || result?.inputs || null
    };
    setScreeningSession(nextSession);
    saveActiveScreening(nextSession);
  };

  return (
    <AuthProvider>
      <Router>
        <div className="app-container">
          <AuthModal />
          <Navbar />
          <main className="main-content">
            <Routes>
              <Route path="/" element={<HomePage />} />
              <Route path="/screen" element={<ScreeningPage onScreeningSuccess={handleScreeningSuccess} />} />
              <Route path="/results" element={<ResultsPage screeningSession={screeningSession} />} />
              <Route path="/records" element={<ScreeningsHistoryPage onOpenRecord={handleScreeningSuccess} />} />
              <Route path="/screenings" element={<ScreeningsHistoryPage onOpenRecord={handleScreeningSuccess} />} />
              <Route path="/about" element={<AboutPage />} />
              <Route path="/system" element={<SystemPage />} />
              <Route path="/login" element={<LoginPage />} />
              <Route path="/signin" element={<LoginPage />} />
              <Route path="/signup" element={<RegisterPage />} />
              <Route path="/register" element={<RegisterPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>
          <Footer />
        </div>
      </Router>
    </AuthProvider>
  );
}
