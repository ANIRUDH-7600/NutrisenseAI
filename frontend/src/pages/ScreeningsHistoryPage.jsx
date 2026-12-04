import React, { useState, useEffect, useCallback } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  ClipboardList,
  RefreshCw,
  AlertTriangle,
  Trash2,
  Eye,
  Plus,
  LogIn,
  ShieldCheck,
  ShieldAlert,
  Calendar,
  X,
  Check
} from 'lucide-react';
import { apiService } from '../services/api';
import { useAuth } from '../context/AuthContext';
import {
  formatPctSafe,
  formatScreeningRecordForResults,
  removeRecordById,
  loadActiveScreening,
  clearActiveScreening
} from '../utils/screeningSession';

function formatRecordDate(isoString) {
  if (!isoString) return 'Unknown date';
  try {
    const dt = new Date(isoString);
    if (Number.isNaN(dt.getTime())) return isoString;
    return dt.toLocaleString(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  } catch {
    return isoString;
  }
}

export default function ScreeningsHistoryPage({ onOpenRecord }) {
  const navigate = useNavigate();
  const { isAuthenticated, isLoading: authLoading, openAuthModal } = useAuth();

  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);
  const [actionError, setActionError] = useState(null);
  const [openingId, setOpeningId] = useState(null);

  const fetchRecords = useCallback(async () => {
    if (!isAuthenticated) {
      setRecords([]);
      setLoading(false);
      return;
    }

    setLoading(true);
    setError(null);
    setActionError(null);
    try {
      const data = await apiService.getScreenings(50, 0);
      setRecords(Array.isArray(data?.screenings) ? data.screenings : []);
    } catch (err) {
      setError(err.message || 'Unable to load screening records.');
    } finally {
      setLoading(false);
    }
  }, [isAuthenticated]);

  useEffect(() => {
    if (!authLoading) {
      fetchRecords();
    }
  }, [authLoading, fetchRecords]);

  const handleOpenRecord = async (record) => {
    setActionError(null);
    setOpeningId(record.screening_id);
    try {
      // Fetch authoritative server record scoped to current authenticated user
      const freshRecord = await apiService.getScreeningById(record.screening_id);
      const formatted = formatScreeningRecordForResults(freshRecord || record);
      if (!formatted) {
        throw new Error('Screening record is missing prediction results.');
      }
      if (onOpenRecord) {
        onOpenRecord(formatted.result, formatted.inputPayload);
      }
      navigate('/results', {
        state: { result: formatted.result, inputPayload: formatted.inputPayload }
      });
    } catch (err) {
      setActionError(err.message || 'Failed to open screening record.');
    } finally {
      setOpeningId(null);
    }
  };

  const handleConfirmDelete = async (screeningId) => {
    setActionError(null);
    setDeletingId(screeningId);
    try {
      await apiService.deleteScreening(screeningId);
      setRecords((prev) => removeRecordById(prev, screeningId));
      setConfirmDeleteId(null);

      // Clear active screening session if the deleted record is currently active
      const active = loadActiveScreening();
      if (active?.result?.screening_id === screeningId) {
        clearActiveScreening();
      }
    } catch (err) {
      setActionError(err.message || 'Failed to delete screening record.');
    } finally {
      setDeletingId(null);
    }
  };

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="container" style={{ paddingTop: '4rem', maxWidth: '600px', textAlign: 'center' }}>
        <div className="card" style={{ padding: '3rem 2rem' }}>
          <div style={{
            width: '3.5rem',
            height: '3.5rem',
            borderRadius: 'var(--radius-full)',
            backgroundColor: 'var(--color-primary-light)',
            color: 'var(--color-primary)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            margin: '0 auto 1.25rem'
          }}>
            <ClipboardList size={28} />
          </div>
          <h2 style={{ fontSize: '1.5rem', marginBottom: '0.65rem' }}>Sign In to View Screening Records</h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem', marginBottom: '1.5rem' }}>
            Screening records are strictly scoped to your authenticated health worker account.
          </p>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => openAuthModal('signin')}
          >
            <LogIn size={16} />
            Sign In
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="container" style={{ paddingTop: '2rem', maxWidth: '1040px' }}>
      <div className="page-header-row" style={{ marginBottom: '1.75rem' }}>
        <div>
          <div style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '0.45rem',
            padding: '0.25rem 0.7rem',
            backgroundColor: 'var(--color-primary-light)',
            color: 'var(--color-primary)',
            borderRadius: 'var(--radius-full)',
            fontSize: '0.8rem',
            fontWeight: 700,
            marginBottom: '0.45rem'
          }}>
            <ClipboardList size={14} />
            <span>Account-Scoped History</span>
          </div>
          <h1 style={{ marginBottom: '0.25rem' }}>Screening Records</h1>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.925rem' }}>
            Review or manage past Scenario-A child undernutrition pre-screenings saved to your account.
          </p>
        </div>

        <div className="action-btn-group">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={fetchRecords}
            disabled={loading}
          >
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            Refresh
          </button>
          <Link to="/screen" className="btn btn-primary btn-sm">
            <Plus size={15} />
            New Screening
          </Link>
        </div>
      </div>

      {actionError && (
        <div
          role="alert"
          style={{
            padding: '0.9rem 1.15rem',
            marginBottom: '1.25rem',
            backgroundColor: 'var(--color-danger-light)',
            border: '1px solid var(--color-danger-border)',
            borderRadius: 'var(--radius-md)',
            color: 'var(--color-danger)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '0.75rem',
            fontSize: '0.875rem'
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <AlertTriangle size={16} />
            {actionError}
          </span>
          <button
            type="button"
            onClick={() => setActionError(null)}
            style={{ background: 'none', border: 'none', color: 'inherit', cursor: 'pointer' }}
            aria-label="Dismiss error"
          >
            <X size={16} />
          </button>
        </div>
      )}

      {/* Loading State */}
      {(loading || authLoading) && (
        <div className="card" style={{ padding: '3rem', textAlign: 'center' }}>
          <RefreshCw size={28} className="spin" style={{ color: 'var(--color-primary)', margin: '0 auto 0.85rem' }} />
          <h3 style={{ fontSize: '1.15rem', marginBottom: '0.35rem' }}>Loading Screening Records...</h3>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
            Fetching your saved Scenario-A screening history.
          </p>
        </div>
      )}

      {/* Error State */}
      {!loading && !authLoading && error && (
        <div className="card" style={{ padding: '2rem', border: '1px solid var(--color-danger-border)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', color: 'var(--color-danger)', marginBottom: '0.5rem' }}>
            <AlertTriangle size={22} />
            <h3 style={{ margin: 0, fontSize: '1.1rem' }}>Unable to Load Screening Records</h3>
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginBottom: '1.25rem' }}>
            {error}
          </p>
          <button type="button" className="btn btn-secondary btn-sm" onClick={fetchRecords}>
            <RefreshCw size={14} />
            Try Again
          </button>
        </div>
      )}

      {/* Empty State */}
      {!loading && !authLoading && !error && records.length === 0 && (
        <div className="card" style={{ padding: '3rem 2rem', textAlign: 'center' }}>
          <div style={{
            width: '3.25rem',
            height: '3.25rem',
            borderRadius: 'var(--radius-full)',
            backgroundColor: 'var(--bg-subtle)',
            color: 'var(--text-muted)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            margin: '0 auto 1rem'
          }}>
            <ClipboardList size={24} />
          </div>
          <h3 style={{ fontSize: '1.25rem', marginBottom: '0.5rem' }}>No Saved Screening Records Yet</h3>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', maxWidth: '460px', margin: '0 auto 1.5rem' }}>
            Completed child screenings are automatically saved to your account when database persistence is active.
          </p>
          <Link to="/screen" className="btn btn-primary">
            <Plus size={16} />
            Start First Screening
          </Link>
        </div>
      )}

      {/* Records List */}
      {!loading && !authLoading && !error && records.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {records.map((rec) => {
            const preds = rec.predictions || {};
            const ageMo = rec.inputs?.child_age_months;
            const isConfirming = confirmDeleteId === rec.screening_id;
            const isDeleting = deletingId === rec.screening_id;
            const isOpening = openingId === rec.screening_id;

            return (
              <div
                key={rec.screening_id}
                className="card"
                style={{
                  padding: '1.25rem 1.5rem',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.9rem'
                }}
              >
                <div style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'flex-start',
                  gap: '1rem',
                  flexWrap: 'wrap'
                }}>
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexWrap: 'wrap' }}>
                      <h3 style={{ margin: 0, fontSize: '1.1rem' }}>
                        {rec.child_name || 'Anonymous Child'}
                      </h3>
                      {ageMo !== undefined && ageMo !== null && (
                        <span style={{
                          fontSize: '0.75rem',
                          fontWeight: 600,
                          padding: '0.15rem 0.55rem',
                          borderRadius: 'var(--radius-full)',
                          backgroundColor: 'var(--bg-subtle)',
                          color: 'var(--text-muted)'
                        }}>
                          {ageMo} months
                        </span>
                      )}
                      <span style={{
                        fontSize: '0.72rem',
                        fontFamily: 'var(--font-mono)',
                        color: 'var(--text-subtle)'
                      }}>
                        {rec.screening_id}
                      </span>
                    </div>
                    <div style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.4rem',
                      fontSize: '0.8rem',
                      color: 'var(--text-subtle)',
                      marginTop: '0.25rem'
                    }}>
                      <Calendar size={13} />
                      <span>{formatRecordDate(rec.created_at)}</span>
                      {rec.model_version && (
                        <>
                          <span>•</span>
                          <span>{rec.model_version}</span>
                        </>
                      )}
                    </div>
                  </div>

                  {/* Actions */}
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => handleOpenRecord(rec)}
                      disabled={isOpening || isDeleting}
                    >
                      <Eye size={14} />
                      {isOpening ? 'Opening...' : 'View Analysis'}
                    </button>

                    {!isConfirming ? (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => setConfirmDeleteId(rec.screening_id)}
                        disabled={isDeleting || isOpening}
                        title="Delete this screening record"
                      >
                        <Trash2 size={14} />
                        Delete
                      </button>
                    ) : (
                      <div style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.35rem',
                        padding: '0.2rem 0.4rem',
                        backgroundColor: 'var(--color-danger-light)',
                        border: '1px solid var(--color-danger-border)',
                        borderRadius: 'var(--radius-sm)'
                      }}>
                        <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--color-danger)', padding: '0 0.25rem' }}>
                          Delete?
                        </span>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => handleConfirmDelete(rec.screening_id)}
                          disabled={isDeleting}
                          style={{
                            backgroundColor: 'var(--color-danger)',
                            color: '#ffffff',
                            padding: '0.25rem 0.55rem',
                            fontSize: '0.75rem'
                          }}
                        >
                          <Check size={13} />
                          {isDeleting ? 'Deleting...' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => setConfirmDeleteId(null)}
                          disabled={isDeleting}
                          style={{ padding: '0.25rem 0.55rem', fontSize: '0.75rem' }}
                        >
                          Cancel
                        </button>
                      </div>
                    )}
                  </div>
                </div>

                {/* Target Summary Badges */}
                <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
                  {['stunting', 'underweight', 'wasting'].map((target) => {
                    const pred = preds[target];
                    if (!pred) return null;
                    const isPos = Boolean(pred.screen_positive);
                    return (
                      <div
                        key={target}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '0.45rem',
                          padding: '0.35rem 0.7rem',
                          borderRadius: 'var(--radius-sm)',
                          backgroundColor: isPos ? 'var(--color-danger-light)' : 'var(--color-success-light)',
                          border: `1px solid ${isPos ? 'var(--color-danger-border)' : 'var(--color-success-border)'}`,
                          fontSize: '0.8rem'
                        }}
                      >
                        {isPos ? (
                          <ShieldAlert size={14} color="var(--color-danger)" />
                        ) : (
                          <ShieldCheck size={14} color="var(--color-success)" />
                        )}
                        <strong style={{ textTransform: 'capitalize' }}>{target}:</strong>
                        <span style={{
                          fontWeight: 700,
                          color: isPos ? 'var(--color-danger)' : 'var(--color-success)'
                        }}>
                          {formatPctSafe(pred.probability, 1)}
                        </span>
                        <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                          ({isPos ? 'Screen Positive' : 'Below Threshold'})
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
