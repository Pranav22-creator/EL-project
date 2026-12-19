/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        industrial: {
          bg: '#050914',
          panel: '#0d1526',
          card: '#111c32',
          border: '#1e2f4d',
          accent: '#38bdf8',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        display: ['Space Grotesk', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      keyframes: {
        gradient: {
          '0%': { backgroundPosition: '0% 50%' },
          '50%': { backgroundPosition: '100% 50%' },
          '100%': { backgroundPosition: '0% 50%' },
        },
        shine: {
          '0%': { backgroundPosition: '100% 0' },
          '100%': { backgroundPosition: '-100% 0' },
        },
        'star-movement-bottom': {
          '0%': { transform: 'translate(0%, 0%)', opacity: '1' },
          '100%': { transform: 'translate(-100%, 0%)', opacity: '0' },
        },
        'star-movement-top': {
          '0%': { transform: 'translate(0%, 0%)', opacity: '1' },
          '100%': { transform: 'translate(100%, 0%)', opacity: '0' },
        },
        'aurora-drift': {
          '0%, 100%': { transform: 'translate3d(-6%, -4%, 0) scale(1)' },
          '50%': { transform: 'translate3d(6%, 5%, 0) scale(1.08)' },
        },
        'aurora-drift-alt': {
          '0%, 100%': { transform: 'translate3d(5%, 3%, 0) scale(1.05)' },
          '50%': { transform: 'translate3d(-5%, -5%, 0) scale(0.96)' },
        },
      },
      animation: {
        gradient: 'gradient 8s linear infinite',
        shine: 'shine 4.5s linear infinite',
        'star-movement-bottom': 'star-movement-bottom 5s linear infinite alternate',
        'star-movement-top': 'star-movement-top 5s linear infinite alternate',
        'aurora-drift': 'aurora-drift 16s ease-in-out infinite',
        'aurora-drift-alt': 'aurora-drift-alt 22s ease-in-out infinite',
      },
    },
  },
  plugins: [],
}
