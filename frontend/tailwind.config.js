/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#F7F6F2',
        surface: '#FFFFFF',
        subtle: '#FAFAF8',
        borderline: '#E4E2DC',
        ink: {
          primary: '#141B29',
          secondary: '#475569',
          muted: '#64748B',
        },
        brand: {
          DEFAULT: '#1E3A8A',
          hover: '#172554',
          soft: '#EFF6FF',
          border: '#BFDBFE',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        serif: ['Georgia', 'Cambria', 'Times New Roman', 'Times', 'serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'monospace'],
      },
      boxShadow: {
        card: '0 1px 2px 0 rgba(20, 27, 41, 0.04), 0 1px 3px 0 rgba(20, 27, 41, 0.03)',
        elevated: '0 4px 12px -2px rgba(20, 27, 41, 0.06), 0 2px 4px -2px rgba(20, 27, 41, 0.04)',
      },
    },
  },
  plugins: [],
};
