import React from 'react';
import { AlertTriangle } from 'lucide-react';

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || 'Unexpected rendering error' };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#090b12] text-[#f4f6fc] flex items-center justify-center p-6">
          <div className="surface-card max-w-md w-full p-6 space-y-3 border-[#f06464]/40">
            <div className="flex items-center gap-2 text-[#f06464]">
              <AlertTriangle className="h-5 w-5" />
              <h1 className="text-lg font-semibold">Application Render Error</h1>
            </div>
            <p className="text-sm text-[#a1abc0]">{this.state.message}</p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: '' })}
              className="rounded-lg bg-[#786bff] px-4 py-2 text-xs font-semibold text-white"
            >
              Recover Interface
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
