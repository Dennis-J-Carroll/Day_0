import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import { engine } from './audio/engine';
import { store } from './state/store';
import './styles.css';

// handy for debugging from the browser console
(window as unknown as { dozen: unknown }).dozen = { engine, store };

engine.restore();

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

if ('serviceWorker' in navigator && import.meta.env.PROD) {
  window.addEventListener('load', () => navigator.serviceWorker.register('./sw.js').catch(() => undefined));
}
