import React from 'react'
import ReactDOM from 'react-dom/client'
import { createBrowserRouter, RouterProvider } from 'react-router-dom'

import { Layout } from './components/Layout'
import { AboutPage } from './pages/About'
import { LearnPage } from './pages/Learn'
import { PracticePage } from './pages/Practice'
import { ProgressPage } from './pages/Progress'
import { QuizPage } from './pages/Quiz'
import { RecordPage } from './pages/Record'
import { TranslatePage } from './pages/Translate'
import { applySettings, store } from './lib/store'
import './styles/index.css'

applySettings(store.get().settings)

const router = createBrowserRouter([
  {
    path: '/',
    element: <Layout />,
    children: [
      { index: true, element: <LearnPage /> },
      { path: 'practice', element: <PracticePage /> },
      { path: 'quiz', element: <QuizPage /> },
      { path: 'translate', element: <TranslatePage /> },
      { path: 'record', element: <RecordPage /> },
      { path: 'progress', element: <ProgressPage /> },
      { path: 'about', element: <AboutPage /> },
      { path: '*', element: <LearnPage /> },
    ],
  },
])

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <RouterProvider router={router} />
  </React.StrictMode>,
)
