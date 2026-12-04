import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

const GITHUB = 'https://github.com/stillwater-sc/mp-dsp-python';

// The notebooks are linked on GitHub, which renders them with their outputs;
// the site does not render them itself.
const notebook = (file, label) => ({
  label,
  link: `${GITHUB}/blob/main/notebooks/${file}`,
});

export default defineConfig({
  site: 'https://stillwater-sc.github.io',
  base: '/mp-dsp-python',
  integrations: [
    starlight({
      title: 'mp-dsp-python -- Mixed-Precision DSP for Python',
      description:
        'Python integration layer for the mixed-precision DSP C++ library: nanobind bindings, matplotlib visualizations and Jupyter notebooks',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: GITHUB,
        },
      ],
      editLink: {
        // Turns the edit link on. Every page sets its own editUrl (from
        // sync-content.mjs, or in a docs/site/*.mdx frontmatter), because
        // this base would be joined with the generated src/content/docs/ path.
        baseUrl: `${GITHUB}/edit/main/docs/`,
      },
      customCss: ['./src/styles/custom.css'],
      sidebar: [
        {
          label: 'Getting Started',
          autogenerate: { directory: 'getting-started' },
        },
        {
          label: 'Guides',
          items: [{ slug: 'dashboard' }],
        },
        {
          label: 'Reference',
          items: [{ slug: 'api-reference' }],
        },
        {
          label: 'Notebooks (on GitHub)',
          items: [
            notebook('02_iir_precision.ipynb', 'Mixed-precision IIR comparison'),
            notebook('03_fir_and_windows.ipynb', 'FIR design, window functions'),
            notebook('04_interactive_precision.ipynb', 'Interactive precision sweep'),
            notebook('05_conditioning.ipynb', 'Envelope, compression, AGC'),
            notebook('06_estimation.ipynb', 'Kalman tracking, LMS adaptive'),
            notebook('07_image_processing.ipynb', '2D filtering, edge detection'),
            notebook('08_sensor_noise.ipynb', 'Sensor noise precision analysis'),
            notebook('09_numerical_analysis.ipynb', 'Stability, sensitivity, condition'),
          ],
        },
        {
          label: 'Development',
          items: [{ slug: 'development/publishing' }],
        },
        {
          label: 'Related',
          items: [
            {
              label: 'mp-dsp documentation (the C++ library)',
              link: 'https://stillwater-sc.github.io/mp-dsp/',
              badge: { text: 'C++', variant: 'tip' },
            },
            {
              label: 'Universal documentation',
              link: 'https://stillwater-sc.github.io/universal/',
            },
            {
              label: 'MTL5 documentation',
              link: 'https://stillwater-sc.github.io/mtl5/',
            },
          ],
        },
      ],
    }),
  ],
});
