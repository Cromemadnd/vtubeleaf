import { useEffect, useState } from 'react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { Dialog } from 'radix-ui';
import { Download } from 'lucide-react';
import { Button } from './components/ui/button';
import { t } from './i18n.ts';

export type ModelSpec = {
  name: string;
  approxMb: number;
  requiredFor: string;
};

export type NativeModelStatus = {
  ready: boolean;
  modelDir: string;
  missing: ModelSpec[];
  present: string[];
  totalMissingMb: number;
};

type DownloadProgress = {
  file: string;
  index: number;
  total: number;
  downloadedBytes: number;
  totalBytes: number | null;
  percent: number;
};

export function NativeModelModal({
  open,
  onOpenChange,
  status,
  onReady,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  status: NativeModelStatus | null;
  onReady: () => void;
}) {
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!open || !isTauri()) return;
    let active = true;
    let unlisten: (() => void) | undefined;
    void listen<DownloadProgress>('native-models-progress', (event) => {
      if (active) setProgress(event.payload);
    }).then((fn) => {
      if (active) unlisten = fn;
      else fn();
    });
    return () => {
      active = false;
      unlisten?.();
    };
  }, [open]);

  async function startDownload() {
    setDownloading(true);
    setError('');
    setProgress(null);
    try {
      const next = await invoke<NativeModelStatus>('download_native_models', { baseUrl: null });
      if (next.ready) {
        onOpenChange(false);
        onReady();
      } else {
        setError(t('nativeModels.incomplete'));
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setDownloading(false);
    }
  }

  return (
    <Dialog.Root open={open} onOpenChange={(v) => !downloading && onOpenChange(v)}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/40" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[min(92vw,460px)] -translate-x-1/2 -translate-y-1/2 rounded-xl border border-border bg-card p-5 text-card-foreground shadow-xl">
          <Dialog.Title className="text-base font-semibold">{t('nativeModels.title')}</Dialog.Title>
          <Dialog.Description className="mt-1.5 text-sm text-muted-foreground">
            {t('nativeModels.description', {
              count: status?.missing.length ?? 0,
              mb: status?.totalMissingMb.toFixed(1) ?? '0',
            })}
          </Dialog.Description>
          {status && status.missing.length > 0 && (
            <ul className="mt-3 max-h-40 space-y-1 overflow-auto rounded-lg bg-secondary/60 p-2.5 text-xs">
              {status.missing.map((m) => (
                <li key={m.name} className="flex items-center justify-between font-mono">
                  <span>{m.name}</span>
                  <span className="text-muted-foreground">{m.approxMb.toFixed(1)} MB</span>
                </li>
              ))}
            </ul>
          )}
          {progress && (
            <div className="mt-3 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span className="truncate font-mono">
                  {progress.file} ({progress.index}/{progress.total})
                </span>
                <span>{progress.percent.toFixed(1)}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-secondary">
                <div
                  className="h-full bg-primary transition-all"
                  style={{ width: `${Math.min(100, Math.max(0, progress.percent))}%` }}
                />
              </div>
            </div>
          )}
          {error && (
            <p className="mt-3 break-all text-xs text-destructive" role="alert">
              {error}
            </p>
          )}
          <div className="mt-4 flex justify-end gap-2">
            <Button variant="outline" disabled={downloading} onClick={() => onOpenChange(false)}>
              {t('app.cancel')}
            </Button>
            <Button disabled={downloading} onClick={() => void startDownload()}>
              <Download aria-hidden="true" />
              {downloading ? t('nativeModels.downloading') : t('nativeModels.downloadNow')}
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
