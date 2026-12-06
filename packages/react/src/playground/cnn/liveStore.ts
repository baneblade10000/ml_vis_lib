import { useSyncExternalStore } from "react";

/**
 * A value the train-worker callback mutates on every tick, outside the React
 * tree. A component reads it with {@link useLiveStore}, so a tick re-renders the
 * components that show the value — not the whole playground.
 */
export type LiveStore<T> = {
  /** Latest value. Read it in an event or render; it changes outside React. */
  readonly value: T;
  /** Replace the value and notify subscribers. */
  set(value: T): void;
  subscribe(listener: () => void): () => void;
  getVersion(): number;
}

export function createLiveStore<T>(initial: T): LiveStore<T> {
  const listeners = new Set<() => void>();
  let current = initial;
  let version = 0;
  return {
    get value() {
      return current;
    },
    set(value) {
      current = value;
      version++;
      for (const listener of listeners) listener();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    getVersion: () => version,
  };
}

/** Re-render whenever the store's value is replaced. */
export function useLiveStore<T>(store: LiveStore<T>): T {
  useSyncExternalStore(store.subscribe, store.getVersion, store.getVersion);
  return store.value;
}
