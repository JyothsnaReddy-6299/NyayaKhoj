/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#EAEFEF',
        surface: '#FFFFFF',
        subtle: '#F4F7F7',
        borderline: '#BFC9D1',
        ink: {
          primary: '#25343F',
          secondary: '#455663',
          muted: '#667885',
        },
        brand: {
          DEFAULT: '#25343F',
          hover: '#1A262E',
          soft: '#FFF3E8',
          border: '#FF9B51',
        },
        accent: {
          DEFAULT: '#FF9B51',
          hover: '#F08637',
          soft: '#FFF3E8',
          border: '#FF9B51',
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
