import { Card, PageHeader } from '../components/ui'

export function AboutPage() {
  return (
    <div className="max-w-3xl">
      <PageHeader
        title="About MediSign"
        subtitle="What this is, what it is not, and exactly what happens to your data."
      />

      <div className="space-y-5">
        <Card>
          <h2 className="text-lg font-bold">Privacy</h2>
          <ul className="mt-3 space-y-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            <li>
              <strong className="text-slate-800 dark:text-slate-200">Your video never leaves this browser.</strong>{' '}
              The camera feed is processed on your machine by MediaPipe. No frame, image or recording
              is uploaded, and none is written to disk.
            </li>
            <li>
              What the server receives is a list of numbers: 33 pose points and 21 points per hand,
              75 points in total, as x, y, z coordinates plus two flags saying which hands were
              visible. 227 numbers per frame.
            </li>
            <li>
              <strong className="text-slate-800 dark:text-slate-200">No face data.</strong> We do not
              use face landmarks, and the skeleton drawings deliberately skip the face points.
            </li>
            <li>
              Clips are only stored when you tick a consent box - on the Record page, or when you
              correct a wrong prediction on the Translate page. You can delete your own clips from
              the Record page.
            </li>
            <li>
              Your learned signs, quiz answers and practice history live in this browser's local
              storage. Clearing site data erases them. They are never uploaded.
            </li>
          </ul>
        </Card>

        <Card>
          <h2 className="text-lg font-bold">Limits — please read</h2>
          <ul className="mt-3 space-y-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            <li>
              MediSign recognises <strong>isolated signs</strong>: one word at a time, from a fixed
              vocabulary of about twenty hospital words plus an “idle” class. It does not understand
              ASL grammar, fingerspelling, facial grammar or continuous sentences.
            </li>
            <li>
              <strong className="text-slate-800 dark:text-slate-200">
                It is not a replacement for a qualified interpreter.
              </strong>{' '}
              For consent, diagnosis, treatment decisions or anything with legal weight, get a human
              interpreter. This is a tool for the first thirty seconds at a desk.
            </li>
            <li>
              Accuracy is limited by data: roughly a dozen videos per sign, mostly from a small
              number of signers. Expect it to work better for people who sign like the people in the
              training set, and worse for everyone else. That is a known fairness problem, not a bug
              we have hidden.
            </li>
            <li>
              Performance depends on lighting, distance and background. The debug toggle in the
              Display menu shows live FPS if things feel slow.
            </li>
          </ul>
        </Card>

        <Card>
          <h2 className="text-lg font-bold">Data and licences</h2>
          <ul className="mt-3 space-y-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            <li>
              Training data comes from <strong>WLASL</strong> (Word-Level American Sign Language), a
              public word-level ASL dataset. WLASL is licensed for{' '}
              <strong>academic and computational use only</strong>. We do not redistribute its
              videos: the reference animations you see are landmark coordinates extracted from a
              representative clip, not the video itself.
            </li>
            <li>
              The idle class and the unseen-signer test set were recorded by us, with consent, as
              landmarks only.
            </li>
            <li>
              Landmark extraction uses Google's MediaPipe. The models run in your browser and on the
              server from the same preprocessing code, so training and serving cannot drift apart.
            </li>
          </ul>
        </Card>

        <Card>
          <h2 className="text-lg font-bold">How it works</h2>
          <ol className="mt-3 list-decimal space-y-2 pl-5 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            <li>MediaPipe finds 75 landmarks per video frame in your browser.</li>
            <li>
              The points are normalised: the body is centred on the shoulder midpoint and scaled by
              shoulder width, and each hand is scaled by its own size. Where you stand and how tall
              you are stop mattering.
            </li>
            <li>
              A motion detector decides when a sign starts and stops, and the segment is resampled to
              exactly 30 frames - the same shape the model saw in training.
            </li>
            <li>A small neural network over that 30 × 227 clip predicts the word.</li>
            <li>
              A smoothing gate only shows a word once the model has been confident about the same
              word several times in a row, so the display does not flicker.
            </li>
          </ol>
        </Card>

        <Card>
          <h2 className="text-lg font-bold">Credits</h2>
          <p className="mt-3 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            MediSign is a university project. It uses WLASL for training data, MediaPipe for landmark
            extraction, PyTorch and ONNX Runtime for the model, FastAPI for the backend, and React
            with Tailwind for this interface. Thank you to everyone who recorded clips for the idle
            class and the test set.
          </p>
        </Card>
      </div>
    </div>
  )
}
