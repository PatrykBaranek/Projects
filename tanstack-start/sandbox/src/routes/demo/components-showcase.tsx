import { createFileRoute } from '@tanstack/react-router'
import { Button } from '#/components/ui/button'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '#/components/ui/card'
import { Input } from '#/components/ui/input'
import { Badge } from '#/components/ui/badge'
import { Heart, Mail, User } from 'lucide-react'
import { useState } from 'react'

interface ComponentInfo {
  name: string
  variant: string
  description: string
}

const componentsList: ComponentInfo[] = [
  {
    name: 'Button',
    variant: 'default',
    description:
      'Reusable button component with multiple variants (default, secondary, destructive, outline, ghost) and sizes (sm, default, lg).',
  },
  {
    name: 'Card',
    variant: 'secondary',
    description:
      'Container component with header and content sections. Perfect for organizing content into focused groups.',
  },
  {
    name: 'Input',
    variant: 'outline',
    description:
      'Flexible input field supporting text, email, password, and other HTML5 input types with support for icons.',
  },
  {
    name: 'Badge',
    variant: 'destructive',
    description:
      'Small status indicator component. Great for labels, tags, and status indicators throughout your UI.',
  },
]

export const Route = createFileRoute('/demo/components-showcase')({
  loader: async () => {
    // SSR: Preload component data on server
    return {
      components: componentsList,
      loadedAt: new Date().toISOString(),
    }
  },
  head: () => ({
    meta: [
      { title: 'Components Showcase - TanStack Start' },
      {
        name: 'description',
        content: 'Explore shadcn UI components integrated with TanStack Start',
      },
    ],
  }),
  component: ComponentsShowcase,
})

function ComponentsShowcase() {
  const { components, loadedAt } = Route.useLoaderData()
  const [inputValue, setInputValue] = useState('')
  const [liked, setLiked] = useState(false)

  return (
    <main className="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100 dark:from-slate-950 dark:to-slate-900 px-4 py-12">
      <div className="max-w-6xl mx-auto">
        <div className="mb-12">
          <h1 className="text-4xl font-bold text-slate-900 dark:text-white mb-2">
            shadcn Components Showcase
          </h1>
          <p className="text-lg text-slate-600 dark:text-slate-400">
            Explore the newly added shadcn UI components integrated with
            TanStack Start
          </p>
        </div>

        <div className="grid gap-8 md:grid-cols-2 lg:grid-cols-3">
          {/* Button Variants Card */}
          <Card>
            <CardHeader>
              <CardTitle>Button Variants</CardTitle>
              <CardDescription>
                Different button styles and sizes
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap gap-2">
                <Button>Default</Button>
                <Button variant="secondary">Secondary</Button>
                <Button variant="destructive">Destructive</Button>
                <Button variant="outline">Outline</Button>
                <Button variant="ghost">Ghost</Button>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button size="sm">Small</Button>
                <Button size="default">Default</Button>
                <Button size="lg">Large</Button>
              </div>
            </CardContent>
          </Card>

          {/* Input Examples Card */}
          <Card>
            <CardHeader>
              <CardTitle>Input Fields</CardTitle>
              <CardDescription>Text input with various states</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-sm font-medium">Default Input</label>
                <Input
                  placeholder="Enter text..."
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                />
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">With Icon</label>
                <div className="relative">
                  <Mail className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
                  <Input
                    placeholder="your@email.com"
                    className="pl-10"
                    type="email"
                  />
                </div>
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">Disabled</label>
                <Input placeholder="Disabled input" disabled />
              </div>
            </CardContent>
          </Card>

          {/* Badge Showcase Card */}
          <Card>
            <CardHeader>
              <CardTitle>Badges</CardTitle>
              <CardDescription>Different badge styles</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap gap-2">
                <Badge>Default</Badge>
                <Badge variant="secondary">Secondary</Badge>
                <Badge variant="destructive">Destructive</Badge>
                <Badge variant="outline">Outline</Badge>
              </div>
              <div className="pt-2 border-t">
                <p className="text-sm font-semibold mb-3">Status Badges</p>
                <div className="flex flex-wrap gap-2">
                  <Badge variant="default" className="bg-green-600">
                    Active
                  </Badge>
                  <Badge
                    variant="secondary"
                    className="bg-yellow-200 text-yellow-900"
                  >
                    Pending
                  </Badge>
                  <Badge variant="destructive">Inactive</Badge>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Interactive Card */}
          <Card>
            <CardHeader>
              <CardTitle>Interactive Example</CardTitle>
              <CardDescription>Click the button to interact</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <Button
                onClick={() => setLiked(!liked)}
                variant={liked ? 'default' : 'outline'}
                className="w-full gap-2"
              >
                <Heart className={`h-4 w-4 ${liked ? 'fill-current' : ''}`} />
                {liked ? 'Liked!' : 'Like This'}
              </Button>
              <div className="text-center">
                <p className="text-sm text-slate-600 dark:text-slate-400">
                  {liked
                    ? '❤️ Thanks for liking!'
                    : '👆 Click the button above'}
                </p>
              </div>
            </CardContent>
          </Card>

          {/* Card Layout Example */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <User className="h-5 w-5" />
                User Profile Card
              </CardTitle>
              <CardDescription>Example profile card layout</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex items-center gap-4">
                <div className="h-12 w-12 rounded-full bg-gradient-to-br from-blue-400 to-purple-500" />
                <div>
                  <p className="font-semibold">John Developer</p>
                  <p className="text-sm text-slate-600 dark:text-slate-400">
                    Full-stack engineer
                  </p>
                </div>
              </div>
              <Button variant="outline" size="sm" className="w-full">
                View Profile
              </Button>
            </CardContent>
          </Card>

          {/* Form Example Card */}
          <Card>
            <CardHeader>
              <CardTitle>Contact Form</CardTitle>
              <CardDescription>Example form with validation</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-sm font-medium">Email</label>
                <Input type="email" placeholder="email@example.com" />
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">Message</label>
                <textarea
                  placeholder="Your message..."
                  className="w-full rounded-md border border-slate-200 bg-white px-3 py-2 text-sm placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-950 dark:border-slate-800 dark:bg-slate-950 dark:text-white"
                  rows={3}
                />
              </div>
              <Button className="w-full">Send Message</Button>
            </CardContent>
          </Card>
        </div>

        {/* Info Section */}
        <Card className="mt-8">
          <CardHeader>
            <CardTitle>About These Components</CardTitle>
            <CardDescription>
              Server-side rendered data loaded at{' '}
              {new Date(loadedAt).toLocaleTimeString()}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid md:grid-cols-2 gap-4">
              {components.map((component) => (
                <div key={component.name}>
                  <h3 className="font-semibold mb-2 flex items-center gap-2">
                    <Badge variant={component.variant as any}>
                      {component.name}
                    </Badge>
                  </h3>
                  <p className="text-sm text-slate-600 dark:text-slate-400">
                    {component.description}
                  </p>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>

        {/* Navigation */}
        <div className="mt-8 flex gap-4 justify-center">
          <a
            href="/"
            className="inline-flex items-center justify-center rounded-md bg-slate-900 text-white px-6 py-2 font-medium hover:bg-slate-800 transition"
          >
            ← Home
          </a>
          <a
            href="/demo/tanstack-query"
            className="inline-flex items-center justify-center rounded-md bg-slate-900 text-white px-6 py-2 font-medium hover:bg-slate-800 transition"
          >
            TanStack Query Demo →
          </a>
        </div>
      </div>
    </main>
  )
}
