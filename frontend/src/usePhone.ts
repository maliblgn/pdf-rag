import { useEffect, useState } from "react";

// Phone layout below Tailwind's md breakpoint: drawer library, full-screen source sheet.
const PHONE_QUERY = "(max-width: 767.98px)";

export const isPhoneNow = () => window.matchMedia(PHONE_QUERY).matches;

export function usePhone(): boolean {
  const [phone, setPhone] = useState(isPhoneNow);
  useEffect(() => {
    const media = window.matchMedia(PHONE_QUERY);
    const onChange = () => setPhone(media.matches);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);
  return phone;
}
