import { createContext, useContext } from "react";

// The public (multi-user) site speaks to the visitor informally ("sen"); a local install keeps
// the formal wording it always had. `pick(formal, informal)` chooses for the current mode.
export const InformalVoice = createContext(false);

export function useVoice() {
  const informal = useContext(InformalVoice);
  return { informal, pick: (formal: string, casual: string) => (informal ? casual : formal) };
}
