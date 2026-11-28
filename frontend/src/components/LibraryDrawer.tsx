import type { ReactNode } from "react";
import { useModal } from "../useModal.ts";
import Icon from "./Icon.tsx";
import Logo from "./Logo.tsx";

interface Props {
  title: string;
  onClose: () => void;
  children: ReactNode;
}

// Phone layout: documents and conversations slide in from the left over a dimmed chat.
export default function LibraryDrawer({ title, onClose, children }: Props) {
  const panel = useModal<HTMLDivElement>(onClose);
  return (
    <div className="drawer-backdrop fixed inset-0 z-40 bg-black/45" onClick={onClose}>
      <div
        ref={panel}
        id="library"
        role="dialog"
        aria-modal="true"
        aria-label="Belgeler ve konuşmalar"
        tabIndex={-1}
        data-testid="library-drawer"
        onClick={(e) => e.stopPropagation()}
        className="drawer-panel flex h-full w-[min(20rem,calc(100vw-3rem))] flex-col bg-sheet pb-[env(safe-area-inset-bottom)] shadow-2xl outline-none"
      >
        <div className="flex shrink-0 items-center gap-2.5 py-1.5 pr-1 pl-3">
          <Logo />
          <span className="text-sm font-semibold tracking-tight">{title}</span>
          <button
            type="button"
            onClick={onClose}
            aria-label="Paneli kapat"
            data-autofocus
            className="ml-auto grid size-11 place-items-center rounded-lg text-muted hover:bg-raised hover:text-ink"
          >
            <Icon name="x" className="size-5" />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}
